using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Avalonia;
using Avalonia.Media.Imaging;
using Avalonia.Styling;
using Avalonia.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using AutoCut.Core.Edition;
using AutoCut.Core.Models;
using AutoCut.Core.Services;
using AutoCut.Desktop.Localization;
using AutoCut.Media.Player;
using AutoCut.Media.Queue;
using AutoCut.Media.Sidecar;

namespace AutoCut.Desktop.ViewModels;

public sealed partial class MainWindowViewModel : ViewModelBase, IDisposable
{
    private readonly SidecarClient _sidecar;
    private readonly ExportQueueService _queueService;
    private readonly LibMpvPlayer _player;
    private readonly UndoRedoManager<List<SegmentItem>> _fallbackUndo =
        new(list => list.Select(s => s.DeepClone()).ToList());
    private readonly Dictionary<string, UndoRedoManager<List<SegmentItem>>> _undoBySource = new(StringComparer.Ordinal);
    private readonly object _ctsLock = new();
    private CancellationTokenSource? _analysisCts;
    private CancellationTokenSource? _installCts;
    private CancellationTokenSource? _filenameRefreshCts;
    private DispatcherTimer? _fallbackPlayTimer;
    private string? _projectFilePath;
    private string _detectedProgramKey = "auto";
    private bool _suppressJumpOnSegmentSelect;
    private bool _edgeTrimUndoRecorded;
    private bool _isLoadingSettings;
    private long _lastPreviewLoadTicks;
    private HashSet<string> _selectedExportIds = new(StringComparer.Ordinal);
    private readonly StringBuilder _installLogBuilder = new();

    private UndoRedoManager<List<SegmentItem>> CurrentUndoRedo
    {
        get
        {
            if (ActiveSource is null) return _fallbackUndo;
            if (!_undoBySource.TryGetValue(ActiveSource.Id, out var mgr))
            {
                mgr = new UndoRedoManager<List<SegmentItem>>(list => list.Select(s => s.DeepClone()).ToList());
                _undoBySource[ActiveSource.Id] = mgr;
            }
            return mgr;
        }
    }

    // Navigation & Shell state
    [ObservableProperty] private WorkspaceStage _currentStage = WorkspaceStage.Source;
    [ObservableProperty] private bool _isDarkTheme = true;
    [ObservableProperty] private LanguageOption _selectedLanguage;
    [ObservableProperty] private bool _isBusy;
    [ObservableProperty] private string _statusBanner = "";
    [ObservableProperty] private string _activeTaskPhase = "";
    [ObservableProperty] private bool _showShortcutsOverlay;
    [ObservableProperty] private bool _showLicensesOverlay;
    [ObservableProperty] private bool _showDiagnosticsOverlay;
    [ObservableProperty] private bool _showSettingsOverlay;
    [ObservableProperty] private bool _showXRayOverlay;
    [ObservableProperty] private bool _showFaceLibraryOverlay;
    [ObservableProperty] private bool _showSetlistOverlay;
    [ObservableProperty] private bool _isDragOver;
    [ObservableProperty] private string _selectedProgramPreset = "auto";
    [ObservableProperty] private double _leftRailWidth = 260;
    [ObservableProperty] private double _timelineHeight = 128;
    [ObservableProperty] private string _inspectorTab = "props";
    [ObservableProperty] private bool _showViewportHud = true;

    // Live Recognition Telemetry state
    [ObservableProperty] private bool _isAnalyzing;
    [ObservableProperty] private double _analysisProgressPercent;
    [ObservableProperty] private string _analysisPhaseLabel = "";
    [ObservableProperty] private string _analysisAccelBadge = "";
    [ObservableProperty] private int _liveDiscoveredCount;
    [ObservableProperty] private int _analysisKeyframesDecoded;
    [ObservableProperty] private int _analysisOcrLinesRead;
    [ObservableProperty] private string _analysisLatestOcrText = "";
    [ObservableProperty] private Bitmap? _analysisPreviewBitmap;

    // Environment Doctor, Mirror Selector & Live Pip Progress state
    [ObservableProperty] private bool _hasEnvWarning;
    [ObservableProperty] private string _envWarningBanner = "";
    [ObservableProperty] private string _envFullDetails = "";
    [ObservableProperty] private string _lastErrorDetails = "";
    [ObservableProperty] private bool _isInstallingDeps;
    [ObservableProperty] private double _installProgressPercent;
    [ObservableProperty] private string _installProgressText = "";
    [ObservableProperty] private string _installLogText = "";
    [ObservableProperty] private PipMirrorOption _selectedPipMirror;
    [ObservableProperty] private string _pythonExecutablePath = "";

    // Project & Multi-Source Event state
    [ObservableProperty] private ProjectDocument _project = new();
    [ObservableProperty] private EventSource? _activeSource;
    [ObservableProperty] private string _eventName = "";
    [ObservableProperty] private string _broadcastDate = DateTime.Now.ToString("yyMMdd");
    [ObservableProperty] private string _activeSourceBroadcastPrefix = "";
    [ObservableProperty] private bool _activeSourceNoAudio;

    // Cut Stage Playback & TMPGEnc Transport state
    [ObservableProperty] private int _currentFrame;
    [ObservableProperty] private double _currentSeconds;
    [ObservableProperty] private double _zoomLevel = 1.0;
    [ObservableProperty] private bool _isPlaying;
    [ObservableProperty] private bool _isLooping;
    [ObservableProperty] private string _selectedPlaybackSpeed = "1.0x";
    [ObservableProperty] private double _volume = 100.0;
    [ObservableProperty] private bool _isMuted;
    [ObservableProperty] private double _currentVuLevel;
    [ObservableProperty] private bool _isMetadataDrawerOpen;
    [ObservableProperty] private bool _isFrameAccurateCut = true;
    [ObservableProperty] private bool _showKeptRangesMode = true;
    [ObservableProperty] private AudioStreamInfo? _selectedPreviewAudioTrack;
    [ObservableProperty] private SegmentRowViewModel? _selectedSegment;
    [ObservableProperty] private string _segmentFilterKind = "all";
    [ObservableProperty] private string _segmentSearchQuery = "";
    [ObservableProperty] private Bitmap? _currentFrameBitmap;
    [ObservableProperty] private Bitmap? _cutLastKeptBitmap;
    [ObservableProperty] private Bitmap? _cutFirstExcludedBitmap;
    [ObservableProperty] private double[]? _waveformPeaks;
    [ObservableProperty] private IReadOnlyList<double> _evidenceTicksSeconds = Array.Empty<double>();
    [ObservableProperty] private IReadOnlyList<double> _keyframeSeconds = Array.Empty<double>();
    [ObservableProperty] private string _newRoleName = "";
    [ObservableProperty] private string _newRoleType = "performer";
    [ObservableProperty] private string _newChapterTitle = "";
    [ObservableProperty] private string _newChapterKind = "song";
    [ObservableProperty] private string _newTagKey = "";
    [ObservableProperty] private string _newTagValue = "";

    // Output Setup & Naming Studio state
    [ObservableProperty] private string _outputDirectory = "";
    [ObservableProperty] private string _selectedVideoCodec = OperatingSystem.IsMacOS() ? "hevc-smart" : "hevc-hw";
    [ObservableProperty] private string _selectedAudioCodec = "copy";
    [ObservableProperty] private string _outputContainer = "auto";
    [ObservableProperty] private string _exportUnit = "segment";
    [ObservableProperty] private bool _isExportQueueTab;
    [ObservableProperty] private NamingPreset? _selectedNamingPreset;
    [ObservableProperty] private string _filenameTemplate = "";
    [ObservableProperty] private string _releaseTag = "";
    [ObservableProperty] private bool _autoGenerateCollage = true;
    [ObservableProperty] private string _collageGrid = "4x4";
    [ObservableProperty] private string _collageTheme = "studio-dark";
    [ObservableProperty] private int _collageTileWidth = 420;
    [ObservableProperty] private string _preflightSummary = "";
    [ObservableProperty] private IReadOnlyList<VideoRangeSpan> _activeRenderRanges = Array.Empty<VideoRangeSpan>();
    [ObservableProperty] private int _totalSelectedExportCount;

    // Internal Dev Tools & Last Collage & AutoSave
    [ObservableProperty] private string _internalDatasetOutputDir = "";
    [ObservableProperty] private string _lastCollagePath = "";
    [ObservableProperty] private string _autoSaveStatusText = "";

    // Record X Live-Cut Bridge (Internal Edition Only)
    [ObservableProperty] private string _recordXServerUrl = "http://127.0.0.1:8765";
    [ObservableProperty] private RecordXLiveJobItem? _selectedRecordXJob;
    [ObservableProperty] private bool _isRecordXSyncing;
    [ObservableProperty] private string _recordXStatusText = "";
    public ObservableCollection<RecordXLiveJobItem> RecordXLiveJobs { get; } = new();
    public bool HasRecordXJobs => RecordXLiveJobs.Count > 0;
    public bool HasSelectedRecordXJob => SelectedRecordXJob is not null;
    public bool CanSyncActiveLiveSource => Edition.EnableRecordXBridge && ActiveSource?.IsLiveRecordingSource == true;

    // Phase 4: Pro Studio X-Ray Inspector, Face Studio & Setlist Sync
    [ObservableProperty] private IReadOnlyList<XRaySamplePoint>? _xRaySamples;
    [ObservableProperty] private double _xRayDurationSeconds = 1.0;
    [ObservableProperty] private string _xRaySummaryText = "";
    [ObservableProperty] private FacePersonRowViewModel? _selectedFacePerson;
    [ObservableProperty] private string _newFacePersonName = "";
    [ObservableProperty] private string _newFacePersonGroup = "";
    [ObservableProperty] private string _faceModelsStatusText = "";
    [ObservableProperty] private string _faceDetectionHintText = "";
    [ObservableProperty] private bool _isFaceBusy;
    [ObservableProperty] private bool _hasFaceModels;
    [ObservableProperty] private bool _isFaceBatchTab;
    [ObservableProperty] private string _setlistInputText = "";
    [ObservableProperty] private string _setlistSummaryText = "";
    [ObservableProperty] private bool _isSetlistBusy;

    public double SelectedStartSeconds => SelectedSegment?.StartSeconds ?? 0.0;
    public double SelectedEndSeconds => SelectedSegment?.EndSeconds ?? 0.0;
    public bool NeedsFaceModelsDownload => !HasFaceModels;
    public bool IsFaceSingleTab => !IsFaceBatchTab;
    public bool HasFacePeople => FacePeople.Count > 0;
    public bool HasDetectedFrameFaces => DetectedFrameFaces.Count > 0;
    public bool HasBatchFaceScanItems => BatchFaceScanItems.Count > 0;
    public string FaceTargetLabel => SelectedFacePerson is not null
        ? Loc.F("Face.TargetSelected", SelectedFacePerson.DisplayName)
        : (!string.IsNullOrWhiteSpace(NewFacePersonName)
            ? Loc.F("Face.TargetNew", NewFacePersonName.Trim())
            : Loc["Face.TargetPickHint"]);
    public ObservableCollection<string> SelectedEvidenceBadges { get; } = new();
    public ObservableCollection<FacePersonRowViewModel> FacePeople { get; } = new();
    public ObservableCollection<DetectedFaceTileViewModel> DetectedFrameFaces { get; } = new();
    public ObservableCollection<FaceScanMatch> FaceScanMatches { get; } = new();
    public ObservableCollection<BatchFaceScanItem> BatchFaceScanItems { get; } = new();
    public ObservableCollection<SetlistMatchPreviewItem> SetlistPreviewItems { get; } = new();

    public bool SuppressAutoSave { get; set; }
    public bool HasAutoSaveSession => ProjectStorage.HasAutoSaveSession;

    public ObservableCollection<EventSource> Sources { get; } = new();
    public ObservableCollection<SegmentRowViewModel> AllSegments { get; } = new();
    public ObservableCollection<SegmentRowViewModel> FilteredSegments { get; } = new();
    public ObservableCollection<FilmstripItemViewModel> FilmstripItems { get; } = new();
    public ObservableCollection<AudioStreamInfo> ActiveAudioStreams { get; } = new();
    public ObservableCollection<string> AvailableStageIds { get; } = new();
    public ObservableCollection<NamingPreset> NamingPresets { get; } = new();
    public ObservableCollection<FilenamePreviewItem> FilenamePreviews { get; } = new();
    public ObservableCollection<ExportPlanJob> PlannedJobs { get; } = new();
    public ObservableCollection<ExportQueueItem> ExportQueue { get; } = new();

    private static readonly string[] DefaultSegmentKinds =
        ["stage", "encore", "mc", "interview", "award", "vcr", "intro", "chart", "promo", "ad", "red_carpet", "other", "unclassified"];
    private static readonly string[] DefaultChapterKinds =
        ["song", "intro", "interlude", "nomination", "reveal", "speech", "outro"];
    private static readonly string[] DefaultParticipantRoleTypes =
        ["performer", "winner", "presenter", "mc", "cameo", "mentioned"];
    private static string DefaultFallbackVideoCodec => OperatingSystem.IsMacOS() ? "hevc-smart" : "hevc-hw";

    private static readonly string[] MacVideoCodecs =
        ["stream-copy", "hevc-smart", "mpeg2-smart", "hevc-hw", "h264-hw", "h264", "ffv1"];

    private static readonly string[] GpuVideoCodecs =
        ["stream-copy", "hevc-smart", "mpeg2-smart", "hevc-hw", "h264-hw", "hevc-nvenc", "h264-nvenc", "hevc-qsv", "h264-qsv", "hevc-amf", "h264-amf", "h264", "ffv1"];

    private static string[] DefaultVideoCodecs => OperatingSystem.IsMacOS() ? MacVideoCodecs : GpuVideoCodecs;

    private static readonly string[] DefaultCollageThemes =
        ["studio-dark", "studio-light", "cinema"];
    private static readonly string[] DefaultExportUnits =
        ["segment", "chapter"];
    private static readonly string[] DefaultProgramPresets =
        ["auto", "generic"];

    public static string NormalizeProgramPreset(string? value)
        => string.Equals(value?.Trim(), "generic", StringComparison.OrdinalIgnoreCase) ? "generic" : "auto";

    public static string NormalizeVideoCodec(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return DefaultFallbackVideoCodec;
        var clean = value.Trim();
        if (string.Equals(clean, "hevc-videotoolbox", StringComparison.OrdinalIgnoreCase))
            return "hevc-hw";
        return DefaultVideoCodecs.Contains(clean, StringComparer.OrdinalIgnoreCase)
            ? clean
            : DefaultFallbackVideoCodec;
    }

    public IReadOnlyList<LanguageOption> Languages => LocalizationService.SupportedLanguages;
    public IReadOnlyList<LicenseEntry> Licenses => LicenseCatalog.All;
    public IReadOnlyList<PipMirrorOption> PipMirrors => SidecarClient.PipMirrors;

    [ObservableProperty] private IReadOnlyList<string> _segmentKinds = DefaultSegmentKinds;
    [ObservableProperty] private IReadOnlyList<string> _chapterKinds = DefaultChapterKinds;
    [ObservableProperty] private IReadOnlyList<string> _participantRoleTypes = DefaultParticipantRoleTypes;
    [ObservableProperty] private IReadOnlyList<string> _programPresets = DefaultProgramPresets;

    public IReadOnlyList<string> PlaybackSpeeds { get; } = ["0.5x", "1.0x", "1.5x", "2.0x"];

    [ObservableProperty] private IReadOnlyList<string> _videoCodecs = DefaultVideoCodecs;

    public IReadOnlyList<string> AudioCodecs { get; } = ["copy", "aac", "flac"];
    public IReadOnlyList<string> OutputContainers => NamingEngine.SupportedContainers;
    public IReadOnlyList<string> CollageGrids { get; } = ["3x3", "4x3", "4x4", "5x4", "5x5"];
    [ObservableProperty] private IReadOnlyList<string> _collageThemes = DefaultCollageThemes;
    [ObservableProperty] private IReadOnlyList<string> _exportUnits = DefaultExportUnits;
    public IReadOnlyList<string> NamingTokens => NamingEngine.SupportedTokens;

    public PlayerCapabilities PlayerCapabilities => _player.Capabilities;
    public LibMpvPlayer Player => _player;

    // Stage & Safe Computed Properties
    public bool IsSourceStage => CurrentStage == WorkspaceStage.Source;
    public bool IsCutStage => CurrentStage == WorkspaceStage.Cut;
    public bool IsOutputSetupStage => CurrentStage == WorkspaceStage.OutputSetup;
    public bool IsOutputStage => CurrentStage == WorkspaceStage.Output;
    public bool IsExportStage => CurrentStage is WorkspaceStage.OutputSetup or WorkspaceStage.Output;
    public bool IsExportClipsTab => !IsExportQueueTab;
    public bool HasMcSegments => AllSegments.Any(s => string.Equals(s.Kind, "mc", StringComparison.OrdinalIgnoreCase));
    public bool HasQueueItems => ExportQueue.Count > 0;
    public bool IsQueueRunning => _queueService.IsRunning;
    public bool HasPendingQueueJobs => ExportQueue.Any(q => q.Status is ExportTaskStatus.Queued or ExportTaskStatus.Interrupted);
    public bool HasFailedQueueJobs => ExportQueue.Any(q => q.Status == ExportTaskStatus.Failed);
    public bool HasQueuedOrRunningJobs => ExportQueue.Any(q => q.Status is ExportTaskStatus.Queued or ExportTaskStatus.Running);
    public bool IsFilterAll => string.Equals(SegmentFilterKind, "all", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterStage => string.Equals(SegmentFilterKind, "stage", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterMc => string.Equals(SegmentFilterKind, "mc", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterAward => string.Equals(SegmentFilterKind, "award", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterEncore => string.Equals(SegmentFilterKind, "encore", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterVcr => string.Equals(SegmentFilterKind, "vcr", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterAd => string.Equals(SegmentFilterKind, "ad", StringComparison.OrdinalIgnoreCase);
    public bool IsFilterUnclassified => string.Equals(SegmentFilterKind, "unclassified", StringComparison.OrdinalIgnoreCase);
    public Thickness TopBarBrandMargin => OperatingSystem.IsMacOS() ? new Thickness(72, 0, 0, 0) : new Thickness(0);
    public bool CanMergeWithPrevious =>
        SelectedSegment is not null && AllSegments.IndexOf(SelectedSegment) is > 0;
    public bool CanMergeWithNext =>
        SelectedSegment is not null && AllSegments.IndexOf(SelectedSegment) is >= 0 and var i && i + 1 < AllSegments.Count;
    public bool IsSelectedKept => SelectedSegment?.IsSelectedForExport == true;
    public string SelectedSegmentTitleSummary => SelectedSegment is null
        ? ""
        : $"{SelectedSegment.DisplayTitle} · {SelectedSegment.DurationText}";
    public bool ShowDockedQueueStrip => HasQueueItems && IsExportClipsTab;
    public bool IsInspectorTabProps => string.Equals(InspectorTab, "props", StringComparison.OrdinalIgnoreCase);
    public bool IsInspectorTabChapters => string.Equals(InspectorTab, "chapters", StringComparison.OrdinalIgnoreCase);
    public bool IsInspectorTabRoles => string.Equals(InspectorTab, "roles", StringComparison.OrdinalIgnoreCase);
    public bool IsInspectorTabTags => string.Equals(InspectorTab, "tags", StringComparison.OrdinalIgnoreCase);
    public string SelectedSegmentInTimecode => SelectedSegment is null
        ? "00:00:00"
        : TimeSpan.FromSeconds(Math.Clamp(SelectedSegment.StartSeconds, 0, 864000)).ToString(@"hh\:mm\:ss\.f");
    public string SelectedSegmentOutTimecode => SelectedSegment is null
        ? "00:00:00"
        : TimeSpan.FromSeconds(Math.Clamp(SelectedSegment.EndSeconds, 0, 864000)).ToString(@"hh\:mm\:ss\.f");
    public string SelectedSegmentDurationText => SelectedSegment?.DurationText ?? "00:00";
    public string McMergeButtonText => Loc.F("Export.MergeMcCount", AllSegments.Count(s => string.Equals(s.Kind, "mc", StringComparison.OrdinalIgnoreCase)));
    public string ExportStageActionText => Loc.F("Cut.GoExportCount", TotalSelectedExportCount);
    public string ExportNowButtonText => Loc.F("Export.ExportCount", TotalSelectedExportCount);
    public string ClipsTabLabel => Loc.F("Export.TabClips", AllSegments.Count);
    public string QueueTabLabel => Loc.F("Export.TabQueue", ExportQueue.Count);
    public IReadOnlySet<string> SelectedExportIds => _selectedExportIds;
    public string SelectedKeepSummaryText => $"{TotalSelectedExportCount} · {TotalKeptDurationText}";
    public bool AllVisibleSelected => FilteredSegments.Count > 0 && FilteredSegments.All(s => s.IsSelectedForExport);
    public bool HasMultipleSources => Sources.Count > 1;
    public bool IsSelectedKindStage => string.Equals(SelectedSegment?.Kind, "stage", StringComparison.OrdinalIgnoreCase);
    public bool IsSelectedKindMc => string.Equals(SelectedSegment?.Kind, "mc", StringComparison.OrdinalIgnoreCase);
    public bool IsSelectedKindAward => string.Equals(SelectedSegment?.Kind, "award", StringComparison.OrdinalIgnoreCase);
    public bool IsSelectedKindEncore => string.Equals(SelectedSegment?.Kind, "encore", StringComparison.OrdinalIgnoreCase);
    public bool IsSelectedKindVcr => string.Equals(SelectedSegment?.Kind, "vcr", StringComparison.OrdinalIgnoreCase);
    public bool IsSelectedKindAd => string.Equals(SelectedSegment?.Kind, "ad", StringComparison.OrdinalIgnoreCase);
    public bool IsNotDarkTheme => !IsDarkTheme;
    public bool IsNotPlaying => !IsPlaying;
    public string PlayPauseLabel => IsPlaying ? Loc["Cut.Pause"] : Loc["Cut.Play"];
    public bool HasSources => Sources.Count > 0;
    public bool HasSelectedSegment => SelectedSegment is not null;
    public string? SelectedSegmentId => SelectedSegment?.Id;
    public int ActiveFrameCount => Math.Max(1, ActiveSource?.FrameCount ?? 1);
    public double ActiveDurationSeconds => ActiveSource is { DurationSeconds: > 0 } ? ActiveSource.DurationSeconds : 1.0;

    public bool HasLocalVideoFile =>
        ActiveSource is not null &&
        !string.IsNullOrWhiteSpace(ActiveSource.FilePath) &&
        File.Exists(ActiveSource.FilePath);

    public bool ShouldShowNativeVideoHost => HasLocalVideoFile && PlayerCapabilities.HardwareDecodeAvailable;
    public bool ShowFallbackFrameImage => !ShouldShowNativeVideoHost;
    public bool AutoDeinterlace => ActiveSource?.IsInterlaced == true;
    public bool IsNotMuted => !IsMuted;
    public bool IsKeyframeCutMode => !IsFrameAccurateCut;
    public bool ShowCutOutRangesMode => !ShowKeptRangesMode;
    public string AnalysisPercentText => $"{Math.Round(AnalysisProgressPercent):0}%";
    public bool HasAnalysisAccel => !string.IsNullOrWhiteSpace(AnalysisAccelBadge);
    public bool HasLiveDiscoveredSegments => LiveDiscoveredCount > 0;

    // Quick segmented pill helpers for Output Setup
    public bool IsContainerAuto => OutputContainer.Equals("auto", StringComparison.OrdinalIgnoreCase);
    public bool IsContainerTs => OutputContainer.Equals("ts", StringComparison.OrdinalIgnoreCase);
    public bool IsContainerMp4 => OutputContainer.Equals("mp4", StringComparison.OrdinalIgnoreCase);
    public bool IsContainerMkv => OutputContainer.Equals("mkv", StringComparison.OrdinalIgnoreCase);
    public bool IsContainerMov => OutputContainer.Equals("mov", StringComparison.OrdinalIgnoreCase);
    public bool IsContainerRestricted => SelectedVideoCodec is "ffv1" or "hevc-smart" or "mpeg2-smart";
    public bool IsMp4Allowed => !IsContainerRestricted;
    public bool IsTsAllowed => !IsContainerRestricted;
    public bool IsMovAllowed => !IsContainerRestricted;
    public bool IsAudioCopy => SelectedAudioCodec.Equals("copy", StringComparison.OrdinalIgnoreCase);
    public bool IsAudioAac => SelectedAudioCodec.Equals("aac", StringComparison.OrdinalIgnoreCase);
    public bool IsAudioFlac => SelectedAudioCodec.Equals("flac", StringComparison.OrdinalIgnoreCase);
    public bool IsVideoCopyMode => SelectedVideoCodec.Equals("stream-copy", StringComparison.OrdinalIgnoreCase);
    public bool IsVideoReencodeMode => !IsVideoCopyMode;
    public string TotalKeptDurationText
    {
        get
        {
            var secs = AllSegments.Where(s => s.IsSelectedForExport).Sum(s => Math.Max(0, s.EndSeconds - s.StartSeconds));
            return TimeSpan.FromSeconds(Math.Clamp(secs, 0, 864000)).ToString(@"hh\:mm\:ss");
        }
    }
    public string ActiveSourceHeaderSpec => ActiveSource is null
        ? ""
        : $"{ActiveSource.VideoCodecName.ToUpperInvariant()} {ActiveSource.ResolutionLabel}";
    public string VideoTechSummary
    {
        get
        {
            if (ActiveSource is null) return "";
            var fps = ActiveSource.VideoFps > 0
                ? ActiveSource.VideoFps
                : (ActiveSource.DurationSeconds > 0 ? ActiveSource.FrameCount / ActiveSource.DurationSeconds : 0);
            var fpsStr = fps > 0 ? $" · {fps:F2} fps" : "";
            var brStr = ActiveSource.VideoBitrateKbps > 0
                ? (ActiveSource.VideoBitrateKbps >= 1000
                    ? $" · {ActiveSource.VideoBitrateKbps / 1000.0:F1} Mbps"
                    : $" · {ActiveSource.VideoBitrateKbps} kbps")
                : "";
            return $"{ActiveSource.VideoCodecName.ToUpperInvariant()} {ActiveSource.ResolutionLabel}{fpsStr}{brStr}";
        }
    }
    public string AudioTechSummary
    {
        get
        {
            if (ActiveSource is null) return "";
            if (ActiveSourceNoAudio || ActiveAudioStreams.Count == 0)
                return Loc["OutputSetup.NoAudio"];
            var track = SelectedPreviewAudioTrack ?? ActiveAudioStreams.FirstOrDefault(a => a.Enabled) ?? ActiveAudioStreams[0];
            var khz = double.TryParse(track.SampleRate, NumberStyles.Any, CultureInfo.InvariantCulture, out var sr) && sr > 0
                ? $" · {sr / 1000.0:0.#}kHz"
                : "";
            var kbps = track.BitrateKbps > 0
                ? $" · {track.BitrateKbps} kbps"
                : (ActiveSource.AudioBitrateKbps > 0 ? $" · {ActiveSource.AudioBitrateKbps} kbps" : "");
            return $"{track.CodecName.ToUpperInvariant()} {track.Channels}ch{khz}{kbps}";
        }
    }
    public string ActiveSourceTotalDuration => ActiveSource is null
        ? "00:00:00"
        : TimeSpan.FromSeconds(Math.Clamp(ActiveSource.DurationSeconds, 0, 864000)).ToString(@"hh\:mm\:ss");
    public string ZoomDisplayText => $"{ZoomLevel:F1}x";
    public bool HasFilmstripItems => FilmstripItems.Count > 0;
    public bool HasLastError => !string.IsNullOrWhiteSpace(LastErrorDetails);
    public bool HasLastCollage => !string.IsNullOrWhiteSpace(LastCollagePath) && File.Exists(LastCollagePath);
    public bool HasInstallLog => !string.IsNullOrWhiteSpace(InstallLogText);
    public bool CanUndo => CurrentUndoRedo.CanUndo;
    public bool CanRedo => CurrentUndoRedo.CanRedo;

    public string ResolvedContainerExt =>
        "." + NamingEngine.ResolveContainerExtension(ActiveSource?.FilePath, OutputContainer, SelectedVideoCodec);

    public string ResolvedContainerHint
    {
        get
        {
            var ext = ResolvedContainerExt;
            if (SelectedVideoCodec is "ffv1" or "hevc-smart" or "mpeg2-smart")
                return Loc.F("OutputSetup.ContainerForcedMkv", ext, SelectedVideoCodec);
            if (OutputContainer.Equals("auto", StringComparison.OrdinalIgnoreCase))
                return Loc.F("OutputSetup.ContainerAutoHint", ext);
            return Loc.F("OutputSetup.ContainerManualHint", ext);
        }
    }

    // Localized dynamic counters
    public string SourcesCountText => Loc.F("Common.SourcesCount", Sources.Count);
    public string FilteredSegmentsCountText => Loc.F("Common.ItemsCount", FilteredSegments.Count);
    public string SelectedCountText => Loc.F("OutputSetup.SelectedCount", TotalSelectedExportCount);
    public string CompletedQueueText => Loc.F("Output.DoneCount", ExportQueue.Count(q => q.Status == ExportTaskStatus.Completed));
    public string PendingQueueText => Loc.F("Output.QueuedCount", ExportQueue.Count(q => q.Status is ExportTaskStatus.Queued or ExportTaskStatus.Running or ExportTaskStatus.Interrupted));
    public string FailedQueueText => Loc.F("Output.FailedCount", ExportQueue.Count(q => q.Status == ExportTaskStatus.Failed));
    public string CollageQueueText => Loc.F("Output.CollagesCount", ExportQueue.Count(q => !string.IsNullOrWhiteSpace(q.CollagePath)));
    public string InstallPercentText => $"{Math.Round(InstallProgressPercent):0}%";

    public string CurrentTimecodeText =>
        TimeSpan.FromSeconds(Math.Clamp(double.IsFinite(CurrentSeconds) ? CurrentSeconds : 0, 0, 864000)).ToString(@"hh\:mm\:ss\.fff");

    public string CurrentFrameSummary => ActiveSource is null
        ? "#0 / 0"
        : $"#{CurrentFrame:N0} / {ActiveSource.FrameCount:N0}";

    public IReadOnlyList<SegmentItem> TimelineSegments =>
        ActiveSource?.Segments is { Count: > 0 } segs ? segs.ToList() : Array.Empty<SegmentItem>();

    public MainWindowViewModel()
    {
        _sidecar = new SidecarClient();
        _queueService = new ExportQueueService(_sidecar);
        _player = new LibMpvPlayer();

        _isLoadingSettings = true;
        try
        {
            var settings = AppSettingsStorage.Load();
            _isDarkTheme = settings.IsDarkTheme;
            _selectedLanguage = LocalizationService.SupportedLanguages.FirstOrDefault(
                l => string.Equals(l.Code, settings.LanguageCode, StringComparison.OrdinalIgnoreCase))
                ?? LocalizationService.SupportedLanguages[0];
            LocalizationService.Instance.CurrentLanguage = _selectedLanguage.Code;
            if (Application.Current is not null)
                Application.Current.RequestedThemeVariant = _isDarkTheme ? ThemeVariant.Dark : ThemeVariant.Light;

            _pythonExecutablePath = !string.IsNullOrWhiteSpace(settings.PythonExecutablePath)
                ? settings.PythonExecutablePath
                : _sidecar.Options.PythonExecutable;
            if (!string.IsNullOrWhiteSpace(settings.PythonExecutablePath))
                _sidecar.Options.PythonExecutable = settings.PythonExecutablePath;

            _selectedPipMirror = SidecarClient.PipMirrors.FirstOrDefault(
                m => string.Equals(m.IndexUrl, settings.PipMirrorUrl, StringComparison.OrdinalIgnoreCase))
                ?? SidecarClient.PipMirrors[0];

            _outputDirectory = !string.IsNullOrWhiteSpace(settings.DefaultOutputDirectory)
                ? settings.DefaultOutputDirectory
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyVideos), "AutoCut Exports");

            if (!string.IsNullOrWhiteSpace(settings.DefaultProgramPreset))
                _selectedProgramPreset = NormalizeProgramPreset(settings.DefaultProgramPreset);
            if (!string.IsNullOrWhiteSpace(settings.DefaultContainer))
                _outputContainer = settings.DefaultContainer;
            if (!string.IsNullOrWhiteSpace(settings.DefaultVideoCodec))
                _selectedVideoCodec = NormalizeVideoCodec(settings.DefaultVideoCodec);
            if (!string.IsNullOrWhiteSpace(settings.DefaultAudioCodec))
                _selectedAudioCodec = settings.DefaultAudioCodec;
            _isMetadataDrawerOpen = settings.IsMetadataDrawerOpen;
            if (settings.LeftRailWidth is >= 180 and <= 480)
                _leftRailWidth = settings.LeftRailWidth;
            if (settings.TimelineHeight is >= 80 and <= 360)
                _timelineHeight = settings.TimelineHeight;
            if (!string.IsNullOrWhiteSpace(settings.RecordXServerUrl))
                _recordXServerUrl = settings.RecordXServerUrl.Trim();
        }
        finally
        {
            _isLoadingSettings = false;
        }

        _releaseTag = Edition.DefaultReleaseTag;
        _statusBanner = Loc["Status.Ready"];
        _envFullDetails = Loc["Env.InitialHint"];

        foreach (var preset in NamingEngine.GetPresets(Edition))
            NamingPresets.Add(preset);
        _selectedNamingPreset = NamingPresets.FirstOrDefault();
        _filenameTemplate = _selectedNamingPreset?.Template ?? "";

        Sources.CollectionChanged += (_, _) =>
        {
            OnPropertyChanged(nameof(SourcesCountText));
            OnPropertyChanged(nameof(HasMultipleSources));
        };
        FilteredSegments.CollectionChanged += (_, _) => OnPropertyChanged(nameof(FilteredSegmentsCountText));
        ExportQueue.CollectionChanged += (_, _) => RaiseQueueStatsChanged();

        _player.PositionChanged += pos =>
        {
            Dispatcher.UIThread.Post(() =>
            {
                if (!double.IsFinite(pos)) return;
                CurrentSeconds = Math.Max(0, pos);
                if (ActiveSource is { DurationSeconds: > 0, FrameCount: > 0 })
                {
                    CurrentFrame = Math.Clamp(
                        (int)Math.Round(pos / ActiveSource.DurationSeconds * ActiveSource.FrameCount),
                        0, ActiveSource.FrameCount - 1);
                }
            });
        };
        _player.PlaybackStateChanged += playing =>
            Dispatcher.UIThread.Post(() => IsPlaying = playing);
        _player.CapabilitiesChanged += _ =>
            Dispatcher.UIThread.Post(() =>
            {
                OnPropertyChanged(nameof(PlayerCapabilities));
                OnPropertyChanged(nameof(ShouldShowNativeVideoHost));
                OnPropertyChanged(nameof(ShowFallbackFrameImage));
            });

        _queueService.ItemUpdated += item =>
        {
            Dispatcher.UIThread.Post(() =>
            {
                item.NotifyUpdated();
                if (!string.IsNullOrWhiteSpace(item.CollagePath))
                    LastCollagePath = item.CollagePath;
                RaiseQueueStatsChanged();
                var locStatus = Loc[$"Enum.{item.Status}"];
                if (locStatus == $"Enum.{item.Status}") locStatus = item.Status.ToString();
                StatusBanner = Loc.F("Status.QueueItemUpdate", item.DisplayName, locStatus);
            });
        };
        _queueService.QueueChanged += () => Dispatcher.UIThread.Post(RaiseQueueStatsChanged);
    }

    private void SaveAppSettingsSafe()
    {
        if (_isLoadingSettings || SuppressAutoSave)
            return;
        try
        {
            AppSettingsStorage.Save(new AppSettings
            {
                IsDarkTheme = IsDarkTheme,
                LanguageCode = SelectedLanguage.Code,
                PythonExecutablePath = PythonExecutablePath,
                PipMirrorUrl = SelectedPipMirror.IndexUrl,
                DefaultOutputDirectory = OutputDirectory,
                DefaultProgramPreset = SelectedProgramPreset,
                DefaultContainer = OutputContainer,
                DefaultVideoCodec = SelectedVideoCodec,
                DefaultAudioCodec = SelectedAudioCodec,
                IsMetadataDrawerOpen = IsMetadataDrawerOpen,
                LeftRailWidth = LeftRailWidth,
                TimelineHeight = TimelineHeight,
                RecordXServerUrl = string.IsNullOrWhiteSpace(RecordXServerUrl) ? "http://127.0.0.1:8765" : RecordXServerUrl.Trim()
            });
        }
        catch { }
    }

    partial void OnPythonExecutablePathChanged(string value)
    {
        if (!string.IsNullOrWhiteSpace(value))
            _sidecar.Options.PythonExecutable = value.Trim();
        SaveAppSettingsSafe();
    }

    partial void OnIsDarkThemeChanged(bool value)
    {
        if (Application.Current is not null)
            Application.Current.RequestedThemeVariant = value ? ThemeVariant.Dark : ThemeVariant.Light;
        OnPropertyChanged(nameof(IsNotDarkTheme));
        SaveAppSettingsSafe();
    }

    partial void OnInspectorTabChanged(string value)
    {
        OnPropertyChanged(nameof(IsInspectorTabProps));
        OnPropertyChanged(nameof(IsInspectorTabChapters));
        OnPropertyChanged(nameof(IsInspectorTabRoles));
        OnPropertyChanged(nameof(IsInspectorTabTags));
    }

    partial void OnSelectedPipMirrorChanged(PipMirrorOption value) => SaveAppSettingsSafe();
    partial void OnIsMetadataDrawerOpenChanged(bool value) => SaveAppSettingsSafe();
    partial void OnSelectedProgramPresetChanged(string value) => SaveAppSettingsSafe();
    partial void OnLeftRailWidthChanged(double value) => SaveAppSettingsSafe();
    partial void OnTimelineHeightChanged(double value) => SaveAppSettingsSafe();

    partial void OnIsPlayingChanged(bool value)
    {
        OnPropertyChanged(nameof(IsNotPlaying));
        OnPropertyChanged(nameof(PlayPauseLabel));
    }

    partial void OnSelectedPlaybackSpeedChanged(string value)
    {
        var numStr = value.TrimEnd('x', 'X');
        if (double.TryParse(numStr, CultureInfo.InvariantCulture, out var speed))
            _player.SetPlaybackSpeed(speed);
    }

    partial void OnVolumeChanged(double value) => _player.SetVolume(value);

    partial void OnIsMutedChanged(bool value)
    {
        OnPropertyChanged(nameof(IsNotMuted));
        _player.SetMute(value);
    }

    partial void OnZoomLevelChanged(double value) => OnPropertyChanged(nameof(ZoomDisplayText));

    partial void OnIsFrameAccurateCutChanged(bool value) => OnPropertyChanged(nameof(IsKeyframeCutMode));

    partial void OnShowKeptRangesModeChanged(bool value)
    {
        OnPropertyChanged(nameof(ShowCutOutRangesMode));
        ApplySegmentFilter();
    }

    partial void OnSelectedPreviewAudioTrackChanged(AudioStreamInfo? value)
    {
        if (value is not null && ActiveSource is not null && ActiveSource.AudioStreams.Count > 0)
        {
            var ordered = ActiveSource.AudioStreams.OrderBy(a => a.Index).ToList();
            var trackOrder = ordered.FindIndex(a => a.Index == value.Index) + 1;
            if (trackOrder > 0)
                _player.SetAudioTrack(trackOrder);
        }
        OnPropertyChanged(nameof(AudioTechSummary));
    }

    partial void OnAnalysisProgressPercentChanged(double value) => OnPropertyChanged(nameof(AnalysisPercentText));
    partial void OnAnalysisAccelBadgeChanged(string value) => OnPropertyChanged(nameof(HasAnalysisAccel));
    partial void OnLiveDiscoveredCountChanged(int value) => OnPropertyChanged(nameof(HasLiveDiscoveredSegments));
    partial void OnInstallProgressPercentChanged(double value) => OnPropertyChanged(nameof(InstallPercentText));
    partial void OnInstallLogTextChanged(string value) => OnPropertyChanged(nameof(HasInstallLog));
    partial void OnLastErrorDetailsChanged(string value) => OnPropertyChanged(nameof(HasLastError));
    partial void OnLastCollagePathChanged(string value) => OnPropertyChanged(nameof(HasLastCollage));

    partial void OnCurrentStageChanged(WorkspaceStage value)
    {
        if (value != WorkspaceStage.Cut)
        {
            StopFallbackPlayTimer();
            _player.Pause();
            IsPlaying = false;
        }
        if (value == WorkspaceStage.Output)
            IsExportQueueTab = true;
        OnPropertyChanged(nameof(IsSourceStage));
        OnPropertyChanged(nameof(IsCutStage));
        OnPropertyChanged(nameof(IsOutputSetupStage));
        OnPropertyChanged(nameof(IsOutputStage));
        OnPropertyChanged(nameof(IsExportStage));
        if (value is WorkspaceStage.OutputSetup or WorkspaceStage.Output)
            RefreshFilenamePreviews();
    }

    partial void OnIsExportQueueTabChanged(bool value)
    {
        OnPropertyChanged(nameof(IsExportClipsTab));
        OnPropertyChanged(nameof(ShowDockedQueueStrip));
    }

    partial void OnSelectedLanguageChanged(LanguageOption value)
    {
        LocalizationService.Instance.CurrentLanguage = value.Code;
        // Refresh all localized dropdown options while keeping selected values intact
        var prevCodec = SelectedVideoCodec;
        var prevTheme = CollageTheme;
        var prevUnit = ExportUnit;
        var prevChKind = NewChapterKind;
        var prevRoleType = NewRoleType;
        var prevSegKind = SelectedSegment?.Kind;
        var prevPreset = SelectedProgramPreset;

        SegmentKinds = [.. DefaultSegmentKinds];
        ChapterKinds = [.. DefaultChapterKinds];
        ParticipantRoleTypes = [.. DefaultParticipantRoleTypes];
        VideoCodecs = [.. DefaultVideoCodecs];
        CollageThemes = [.. DefaultCollageThemes];
        ExportUnits = [.. DefaultExportUnits];
        ProgramPresets = [.. DefaultProgramPresets];

        if (SelectedSegment is not null && !string.IsNullOrEmpty(prevSegKind))
            SelectedSegment.Kind = prevSegKind;
        SelectedVideoCodec = prevCodec;
        CollageTheme = prevTheme;
        ExportUnit = prevUnit;
        NewChapterKind = prevChKind;
        NewRoleType = prevRoleType;
        SelectedProgramPreset = prevPreset;
        foreach (var q in ExportQueue)
            q.NotifyUpdated();

        // Refresh all computed localized properties immediately
        OnPropertyChanged(nameof(PlayPauseLabel));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        OnPropertyChanged(nameof(SourcesCountText));
        OnPropertyChanged(nameof(FilteredSegmentsCountText));
        OnPropertyChanged(nameof(SelectedCountText));
        OnPropertyChanged(nameof(TotalKeptDurationText));
        OnPropertyChanged(nameof(McMergeButtonText));
        OnPropertyChanged(nameof(ExportStageActionText));
        OnPropertyChanged(nameof(ExportNowButtonText));
        OnPropertyChanged(nameof(ClipsTabLabel));
        OnPropertyChanged(nameof(QueueTabLabel));
        OnPropertyChanged(nameof(AudioTechSummary));
        if (!HasSources && !IsBusy && !HasQueueItems)
            StatusBanner = Loc["Status.Ready"];
        RaiseQueueStatsChanged();
        SaveAppSettingsSafe();
    }

    partial void OnSegmentFilterKindChanged(string value)
    {
        OnPropertyChanged(nameof(IsFilterAll));
        OnPropertyChanged(nameof(IsFilterStage));
        OnPropertyChanged(nameof(IsFilterMc));
        OnPropertyChanged(nameof(IsFilterAward));
        OnPropertyChanged(nameof(IsFilterEncore));
        OnPropertyChanged(nameof(IsFilterVcr));
        OnPropertyChanged(nameof(IsFilterAd));
        OnPropertyChanged(nameof(IsFilterUnclassified));
        ApplySegmentFilter();
    }

    partial void OnSelectedNamingPresetChanged(NamingPreset? value)
    {
        if (value is not null)
        {
            FilenameTemplate = value.Template;
            RefreshFilenamePreviews();
        }
    }

    partial void OnFilenameTemplateChanged(string value) => RefreshFilenamePreviews();
    partial void OnReleaseTagChanged(string value) => RefreshFilenamePreviews();
    partial void OnBroadcastDateChanged(string value) => RefreshFilenamePreviews();
    partial void OnEventNameChanged(string value) => RefreshFilenamePreviews();
    partial void OnOutputDirectoryChanged(string value)
    {
        RefreshFilenamePreviews();
        SaveAppSettingsSafe();
    }
    partial void OnSegmentSearchQueryChanged(string value) => ApplySegmentFilter();

    partial void OnSelectedVideoCodecChanged(string value)
    {
        var exact = !string.Equals(value, "stream-copy", StringComparison.OrdinalIgnoreCase);
        if (IsFrameAccurateCut != exact)
            IsFrameAccurateCut = exact;
        OnPropertyChanged(nameof(ResolvedContainerExt));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        OnPropertyChanged(nameof(IsContainerRestricted));
        OnPropertyChanged(nameof(IsMp4Allowed));
        OnPropertyChanged(nameof(IsTsAllowed));
        OnPropertyChanged(nameof(IsMovAllowed));
        OnPropertyChanged(nameof(IsVideoCopyMode));
        OnPropertyChanged(nameof(IsVideoReencodeMode));
        RefreshFilenamePreviews();
        SaveAppSettingsSafe();
    }

    partial void OnSelectedAudioCodecChanged(string value)
    {
        OnPropertyChanged(nameof(IsAudioCopy));
        OnPropertyChanged(nameof(IsAudioAac));
        OnPropertyChanged(nameof(IsAudioFlac));
        RefreshFilenamePreviews();
        SaveAppSettingsSafe();
    }

    partial void OnOutputContainerChanged(string value)
    {
        OnPropertyChanged(nameof(ResolvedContainerExt));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        OnPropertyChanged(nameof(IsContainerAuto));
        OnPropertyChanged(nameof(IsContainerTs));
        OnPropertyChanged(nameof(IsContainerMp4));
        OnPropertyChanged(nameof(IsContainerMkv));
        OnPropertyChanged(nameof(IsContainerMov));
        RefreshFilenamePreviews();
        SaveAppSettingsSafe();
    }

    partial void OnActiveSourceBroadcastPrefixChanged(string value)
    {
        if (ActiveSource is not null)
        {
            ActiveSource.BroadcastPrefix = value.Trim();
            RefreshFilenamePreviews();
        }
    }

    partial void OnActiveSourceNoAudioChanged(bool value)
    {
        if (ActiveSource is not null)
            ActiveSource.NoAudio = value;
        OnPropertyChanged(nameof(AudioTechSummary));
    }

    partial void OnCurrentFrameChanged(int value)
    {
        OnPropertyChanged(nameof(CurrentFrameSummary));
        if (ActiveSource is not null)
        {
            ActiveSource.ViewState.CurrentFrame = value;
            CurrentSeconds = TimelineOperations.FrameToSeconds(value, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
            UpdateVuMeterFromWaveform(value, ActiveSource.FrameCount);
        }
        OnPropertyChanged(nameof(CurrentTimecodeText));
    }

    private void UpdateVuMeterFromWaveform(int frame, int frameCount)
    {
        if (IsMuted || WaveformPeaks is not { Length: > 0 } || frameCount <= 0)
        {
            CurrentVuLevel = 0;
            return;
        }
        var exactIdx = Math.Clamp((double)frame / frameCount * (WaveformPeaks.Length - 1), 0.0, WaveformPeaks.Length - 1);
        var lo = (int)Math.Floor(exactIdx);
        var hi = Math.Min(WaveformPeaks.Length - 1, lo + 1);
        var frac = exactIdx - lo;
        var a0 = double.IsFinite(WaveformPeaks[lo]) ? Math.Clamp(WaveformPeaks[lo], 0.0, 1.0) : 0.0;
        var a1 = double.IsFinite(WaveformPeaks[hi]) ? Math.Clamp(WaveformPeaks[hi], 0.0, 1.0) : 0.0;
        var target = (a0 + (a1 - a0) * frac) * (Volume / 100.0);
        // Smooth exponential attack / release envelope without fabricating stereo differences
        var smoothed = target >= CurrentVuLevel
            ? CurrentVuLevel * 0.25 + target * 0.75
            : CurrentVuLevel * 0.65 + target * 0.35;
        CurrentVuLevel = Math.Clamp(smoothed, 0.0, 1.0);
    }

    partial void OnActiveSourceChanged(EventSource? value)
    {
        StopFallbackPlayTimer();
        RebuildSegmentViewModels();
        RebuildAudioStreamsView();
        FilmstripItems.Clear();
        WaveformPeaks = null;
        EvidenceTicksSeconds = Array.Empty<double>();
        KeyframeSeconds = Array.Empty<double>();
        DetectedFrameFaces.Clear();
        FaceScanMatches.Clear();
        BatchFaceScanItems.Clear();
        OnPropertyChanged(nameof(HasDetectedFrameFaces));
        OnPropertyChanged(nameof(HasBatchFaceScanItems));
        CutLastKeptBitmap = null;
        CutFirstExcludedBitmap = null;
        CurrentFrameBitmap = null;

        if (value is not null)
        {
            CurrentFrame = Math.Clamp(value.ViewState.CurrentFrame, 0, Math.Max(0, value.FrameCount - 1));
            ZoomLevel = Math.Clamp(value.ViewState.ZoomLevel, 1.0, 16.0);
            ActiveSourceBroadcastPrefix = value.BroadcastPrefix ?? "";
            ActiveSourceNoAudio = value.NoAudio;
            // Automatic deinterlacing: enabled transparently for interlaced broadcast feeds, off for progressive.
            _player.Deinterlace = value.IsInterlaced;
            if (HasLocalVideoFile)
            {
                var startSec = TimelineOperations.FrameToSeconds(CurrentFrame, value.FrameCount, value.DurationSeconds);
                _player.LoadFile(value.FilePath, startSec);
                _ = LoadSourceVisualsAsync(value);
            }
        }
        else
        {
            CurrentFrame = 0;
            CurrentSeconds = 0;
            ActiveSourceBroadcastPrefix = "";
            ActiveSourceNoAudio = false;
        }

        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        OnPropertyChanged(nameof(CurrentFrameSummary));
        OnPropertyChanged(nameof(ActiveFrameCount));
        OnPropertyChanged(nameof(ActiveDurationSeconds));
        OnPropertyChanged(nameof(HasLocalVideoFile));
        OnPropertyChanged(nameof(ShouldShowNativeVideoHost));
        OnPropertyChanged(nameof(ShowFallbackFrameImage));
        OnPropertyChanged(nameof(ActiveSourceHeaderSpec));
        OnPropertyChanged(nameof(VideoTechSummary));
        OnPropertyChanged(nameof(AudioTechSummary));
        OnPropertyChanged(nameof(ActiveSourceTotalDuration));
        OnPropertyChanged(nameof(HasFilmstripItems));
        OnPropertyChanged(nameof(ResolvedContainerExt));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        OnPropertyChanged(nameof(CanSyncActiveLiveSource));
        RefreshFilenamePreviews();
    }

    partial void OnSelectedSegmentChanged(SegmentRowViewModel? value)
    {
        OnPropertyChanged(nameof(HasSelectedSegment));
        OnPropertyChanged(nameof(SelectedSegmentId));
        OnPropertyChanged(nameof(SelectedSegmentInTimecode));
        OnPropertyChanged(nameof(SelectedSegmentOutTimecode));
        OnPropertyChanged(nameof(SelectedSegmentDurationText));
        OnPropertyChanged(nameof(SelectedStartSeconds));
        OnPropertyChanged(nameof(SelectedEndSeconds));
        OnPropertyChanged(nameof(CanMergeWithPrevious));
        OnPropertyChanged(nameof(CanMergeWithNext));
        OnPropertyChanged(nameof(IsSelectedKept));
        OnPropertyChanged(nameof(SelectedSegmentTitleSummary));
        RaiseSelectedKindPropertiesChanged();
        RefreshSelectedEvidenceBadges();
        CutLastKeptBitmap = null;
        CutFirstExcludedBitmap = null;
        if (ActiveSource is not null)
            ActiveSource.ViewState.SelectedSegmentId = value?.Id;
        if (value is not null)
        {
            if (!_suppressJumpOnSegmentSelect)
                JumpToFrame(value.StartFrame);
            if (IsLooping)
                _player.SetLoopRange(value.StartSeconds, value.EndSeconds);
        }
    }

    // --- Environment Doctor, Mirror Selector & Real-Time Streaming Installer ---
    [RelayCommand]
    public async Task CheckEnvironmentAsync()
    {
        try
        {
            var res = await _sidecar.CheckEnvironmentAsync();
            EnvFullDetails = res.FullDetails;
            if (!res.FullAiReady)
            {
                HasEnvWarning = true;
                EnvWarningBanner = !res.CoreReady
                    ? Loc.F("Env.CoreMissing", res.Summary)
                    : Loc.F("Env.AiDepsMissing", string.Join(", ", res.MissingAiPackages));
            }
            else
            {
                HasEnvWarning = false;
                EnvWarningBanner = Loc.F("Env.ReadySummary", res.PythonVersion);
            }
        }
        catch (Exception ex)
        {
            HasEnvWarning = true;
            EnvWarningBanner = Loc.F("Env.CheckError", ex.Message);
            EnvFullDetails = ex.ToString();
        }
    }

    [RelayCommand]
    private async Task InstallPythonDepsAsync()
    {
        if (IsInstallingDeps) return;
        CancellationTokenSource? prevCts;
        var cts = new CancellationTokenSource();
        lock (_ctsLock)
        {
            prevCts = _installCts;
            _installCts = cts;
        }
        SafeCancel(prevCts);

        IsInstallingDeps = true;
        IsBusy = true;
        InstallProgressPercent = 5;
        InstallProgressText = Loc.F("Env.InstallingFromMirror", SelectedPipMirror.Label);
        _installLogBuilder.Clear();
        InstallLogText = "";
        StatusBanner = InstallProgressText;

        try
        {
            var res = await _sidecar.InstallDependenciesAsync(
                indexUrl: SelectedPipMirror.IndexUrl,
                onProgress: prog => Dispatcher.UIThread.Post(() =>
                {
                    InstallProgressPercent = prog.Percent;
                    InstallProgressText = $"{Math.Round(prog.Percent):0}% · {prog.CurrentStep}";
                    ActiveTaskPhase = InstallProgressText;
                    _installLogBuilder.AppendLine(prog.LogLine);
                    // Keep last ~4000 chars for smooth TextBox rendering
                    if (_installLogBuilder.Length > 4000)
                        _installLogBuilder.Remove(0, _installLogBuilder.Length - 4000);
                    InstallLogText = _installLogBuilder.ToString();
                }),
                ct: cts.Token);

            if (res.ExitCode == 0)
            {
                InstallProgressPercent = 100;
                InstallProgressText = Loc["Env.InstallSuccess"];
                StatusBanner = Loc["Env.InstallSuccess"];
                LastErrorDetails = "";
                await CheckEnvironmentAsync();
            }
            else
            {
                var summary = SidecarClient.ExtractReadableError(res.StdErr, res.ExitCode);
                LastErrorDetails = $"{res.StdOut}\n{res.StdErr}".Trim();
                InstallProgressText = Loc.F("Env.InstallFailed", summary);
                StatusBanner = InstallProgressText;
            }
        }
        catch (OperationCanceledException)
        {
            InstallProgressText = Loc["Env.InstallCancelled"];
            StatusBanner = Loc["Env.InstallCancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Env.InstallFailedPrefix"], ex);
        }
        finally
        {
            lock (_ctsLock)
            {
                if (ReferenceEquals(_installCts, cts))
                    _installCts = null;
            }
            cts.Dispose();
            IsInstallingDeps = false;
            IsBusy = false;
            ActiveTaskPhase = "";
        }
    }

    [RelayCommand]
    private void CancelInstallDeps()
    {
        CancellationTokenSource? cts;
        lock (_ctsLock) { cts = _installCts; }
        SafeCancel(cts);
        StatusBanner = Loc["Env.InstallCancelled"];
    }

    [RelayCommand]
    private void SwitchStage(string stageName)
    {
        if (Enum.TryParse<WorkspaceStage>(stageName, true, out var stage))
            CurrentStage = stage;
    }

    [RelayCommand]
    private void ToggleTheme() => IsDarkTheme = !IsDarkTheme;

    [RelayCommand]
    private void SetTheme(string? theme)
    {
        if (string.Equals(theme, "dark", StringComparison.OrdinalIgnoreCase))
            IsDarkTheme = true;
        else if (string.Equals(theme, "light", StringComparison.OrdinalIgnoreCase))
            IsDarkTheme = false;
    }

    [RelayCommand] private void ToggleShortcuts() => ShowShortcutsOverlay = !ShowShortcutsOverlay;
    [RelayCommand] private void ToggleLicenses() => ShowLicensesOverlay = !ShowLicensesOverlay;
    [RelayCommand] private void ToggleDiagnostics() => ShowDiagnosticsOverlay = !ShowDiagnosticsOverlay;
    [RelayCommand] private void ToggleSettings() => ShowSettingsOverlay = !ShowSettingsOverlay;
    [RelayCommand] private void ToggleViewportHud() => ShowViewportHud = !ShowViewportHud;
    [RelayCommand] private void SetInspectorTab(string? tab)
    {
        if (!string.IsNullOrWhiteSpace(tab))
            InspectorTab = tab.Trim().ToLowerInvariant();
    }
    [RelayCommand]
    private void OpenXRay()
    {
        if (SelectedSegment is null) return;
        ShowXRayOverlay = true;
        _ = LoadXRayAsync();
    }
    [RelayCommand] private void CloseXRay() => ShowXRayOverlay = false;

    [RelayCommand]
    private void ToggleFaceLibrary()
    {
        ShowFaceLibraryOverlay = !ShowFaceLibraryOverlay;
        if (ShowFaceLibraryOverlay)
            _ = RefreshFaceLibraryAsync();
    }
    [RelayCommand] private void CloseFaceLibrary() => ShowFaceLibraryOverlay = false;

    [RelayCommand]
    private void ToggleSetlist() => ShowSetlistOverlay = !ShowSetlistOverlay;
    [RelayCommand] private void CloseSetlist() => ShowSetlistOverlay = false;

    /// <summary>
    /// Auto-detects show type, broadcast date, event name, prefix, naming preset,
    /// and matching output container/codec without asking the user to pick show presets manually.
    /// </summary>
    private void ApplyInferredSourceMetadata(EventSource src, JsonElement? sidecarInferred = null, bool forceUpdate = false)
    {
        var inferred = NamingEngine.InferSourceMetadata(src.FilePath);
        string? date = inferred.Date;
        string? showName = inferred.EventName;
        string? prefix = inferred.BroadcastPrefix;
        string? preset = inferred.ProgramPreset;
        string? namingPresetId = inferred.NamingPresetId;

        if (sidecarInferred is { ValueKind: JsonValueKind.Object } inf)
        {
            if (inf.TryGetProperty("date", out var dEl) && !string.IsNullOrWhiteSpace(dEl.GetString()))
                date = dEl.GetString();
            if (inf.TryGetProperty("event", out var evEl) && !string.IsNullOrWhiteSpace(evEl.GetString()))
                showName = evEl.GetString();
            else if (inf.TryGetProperty("show_name", out var sEl) && !string.IsNullOrWhiteSpace(sEl.GetString()))
                showName = sEl.GetString();
            if (inf.TryGetProperty("broadcast_prefix", out var bpEl) && !string.IsNullOrWhiteSpace(bpEl.GetString()))
                prefix = bpEl.GetString();
            if (inf.TryGetProperty("program_preset", out var ppEl) && !string.IsNullOrWhiteSpace(ppEl.GetString()))
                preset = ppEl.GetString();
            if (inf.TryGetProperty("naming_preset", out var npEl) && !string.IsNullOrWhiteSpace(npEl.GetString()))
                namingPresetId = npEl.GetString();
        }

        _detectedProgramKey = string.IsNullOrWhiteSpace(preset) ? "auto" : preset;

        if (!string.IsNullOrWhiteSpace(prefix) && (forceUpdate || string.IsNullOrWhiteSpace(src.BroadcastPrefix)))
            src.BroadcastPrefix = prefix;

        if (!string.IsNullOrWhiteSpace(date))
            BroadcastDate = date;

        if (!string.IsNullOrWhiteSpace(showName) && (forceUpdate || string.IsNullOrWhiteSpace(EventName) || Sources.Count <= 1))
            EventName = showName;

        if (forceUpdate || SelectedNamingPreset is null)
        {
            var matchedPreset = NamingPresets.FirstOrDefault(p => p.Id == namingPresetId);
            if (matchedPreset is not null)
                SelectedNamingPreset = matchedPreset;
        }

        // Default to cross-platform frame-accurate smart render / hardware encoder
        if (forceUpdate && !string.IsNullOrWhiteSpace(src.FilePath))
        {
            var isInterlaced = src.IsInterlaced;
            if (src.VideoCodecName.Equals("mpeg2video", StringComparison.OrdinalIgnoreCase) && isInterlaced)
            {
                SelectedVideoCodec = "mpeg2-smart";
            }
            else if (src.VideoCodecName.Equals("hevc", StringComparison.OrdinalIgnoreCase) && !isInterlaced)
            {
                SelectedVideoCodec = Path.GetExtension(src.FilePath).Equals(".mkv", StringComparison.OrdinalIgnoreCase)
                    ? "hevc-smart"
                    : "hevc-hw";
            }
            else if (!isInterlaced)
            {
                SelectedVideoCodec = "hevc-hw";
            }
            else
            {
                SelectedVideoCodec = "h264";
            }
        }

        if (!string.IsNullOrWhiteSpace(EventName))
        {
            foreach (var seg in src.Segments)
            {
                if (string.IsNullOrWhiteSpace(seg.Event))
                    seg.Event = EventName;
            }
        }

        if (ReferenceEquals(ActiveSource, src))
            ActiveSourceBroadcastPrefix = src.BroadcastPrefix;
    }

    /// <summary>
    /// Internal-only in-memory fixture used exclusively by CI --smoke-test (never exposed in UI).
    /// </summary>
    internal void LoadInMemorySmokeFixture()
    {
        var src = new EventSource
        {
            DisplayName = "260116 KBS2 SmokeTest.mp4",
            FilePath = "260116 KBS2 SmokeTest.mp4",
            FrameCount = 3000,
            DurationSeconds = 100.0,
            ResolutionLabel = "1080p",
            VideoCodecName = "h264",
            BroadcastPrefix = "260116 KBS2",
            AnalysisStatus = "indexed",
            AudioStreams = [new AudioStreamInfo { Index = 1, CodecName = "aac", Channels = 2, SampleRate = "48000", Language = "kor", Enabled = true }],
            SelectedAudioStreams = [1],
            Segments =
            [
                new SegmentItem { Id = "stage-01", Kind = "stage", Artist = "TestArtist", Title = "TestSong", StartFrame = 0, EndFrame = 1500, StartSeconds = 0, EndSeconds = 50 },
                new SegmentItem { Id = "mc-01", Kind = "mc", Title = "Talk", StartFrame = 1500, EndFrame = 3000, StartSeconds = 50, EndSeconds = 100 }
            ]
        };
        Sources.Add(src);
        Project.Sources.Add(src);
        ApplyInferredSourceMetadata(src, null, forceUpdate: true);
        ActiveSource = src;
        OnPropertyChanged(nameof(HasSources));
        SelectAllStages();
    }

    public async Task ImportMediaFileAsync(string filePath)
    {
        if (!File.Exists(filePath))
            return;

        IsBusy = true;
        StatusBanner = Loc.F("Status.Inspecting", Path.GetFileName(filePath));
        try
        {
            var workDir = Path.Combine(
                _sidecar.Options.RepositoryRoot, ".autocut-work",
                $"ui-{SanitizeId(Path.GetFileNameWithoutExtension(filePath))}-{DateTime.UtcNow:HHmmss}");
            Directory.CreateDirectory(workDir);

            using var doc = await _sidecar.InspectAsync(filePath, workDir);
            var root = doc.RootElement;
            var video = root.GetProperty("video");
            var height = video.TryGetProperty("height", out var hEl) ? hEl.GetInt32() : 1080;
            var fieldOrder = video.TryGetProperty("field_order", out var foEl) ? foEl.GetString() ?? "progressive" : "progressive";
            var scan = fieldOrder is "tt" or "bb" or "tb" or "bt" ? "i" : "p";

            var audioList = new List<AudioStreamInfo>();
            var totalAudioKbps = 0;
            if (root.TryGetProperty("audio", out var audioArr))
            {
                foreach (var a in audioArr.EnumerateArray())
                {
                    var aKbps = ParseBitrateKbps(a);
                    totalAudioKbps += aKbps;
                    audioList.Add(new AudioStreamInfo
                    {
                        Index = a.GetProperty("index").GetInt32(),
                        CodecName = a.TryGetProperty("codec_name", out var cn) ? cn.GetString() ?? "" : "",
                        Channels = a.TryGetProperty("channels", out var ch) ? ch.GetInt32() : 2,
                        SampleRate = a.TryGetProperty("sample_rate", out var sr) ? sr.GetString() ?? "" : "",
                        Language = a.TryGetProperty("language", out var lg) ? lg.GetString() ?? "" : "",
                        Title = a.TryGetProperty("title", out var tt) ? tt.GetString() ?? "" : "",
                        BitrateKbps = aKbps,
                        Enabled = true
                    });
                }
            }

            var frameCount = root.GetProperty("frame_count").GetInt32();
            var duration = root.GetProperty("duration").GetDouble();
            var fileSize = new FileInfo(filePath).Length;
            var videoFps = ParseRationalFps(video.TryGetProperty("avg_frame_rate", out var afr) ? afr.GetString() : null)
                ?? ParseRationalFps(video.TryGetProperty("r_frame_rate", out var rfr) ? rfr.GetString() : null)
                ?? (duration > 0 ? frameCount / duration : 0);
            var videoBitrateKbps = ParseBitrateKbps(video);
            if (videoBitrateKbps <= 0 && duration > 0 && fileSize > 0)
            {
                var totalKbps = (int)Math.Round((double)fileSize * 8.0 / duration / 1000.0);
                videoBitrateKbps = Math.Max(0, totalKbps - totalAudioKbps);
            }

            var src = new EventSource
            {
                FilePath = filePath,
                DisplayName = Path.GetFileName(filePath),
                WorkspaceDir = workDir,
                SourceFingerprint = root.GetProperty("source_fingerprint").GetString() ?? "",
                SourceSize = fileSize,
                FrameCount = frameCount,
                DurationSeconds = duration,
                FirstPts = root.GetProperty("first_pts").GetInt64(),
                EndPts = root.GetProperty("end_pts").GetInt64(),
                VideoTimeBase = root.GetProperty("time_base").GetString() ?? "1/90000",
                VideoStreamIndex = video.GetProperty("index").GetInt32(),
                VideoCodecName = video.TryGetProperty("codec_name", out var vc) ? vc.GetString() ?? "" : "",
                VideoFps = videoFps,
                VideoBitrateKbps = videoBitrateKbps,
                AudioBitrateKbps = audioList.FirstOrDefault()?.BitrateKbps ?? 0,
                FieldOrder = fieldOrder,
                ResolutionLabel = $"{height}{scan}",
                AudioStreams = audioList,
                SelectedAudioStreams = audioList.Select(a => a.Index).ToList(),
                AnalysisStatus = "indexed",
                Segments = TimelineOperations.CreateManualTimeline(frameCount, duration)
            };

            JsonElement? inferredEl = root.TryGetProperty("inferred_metadata", out var inf) ? inf : null;
            ApplyInferredSourceMetadata(src, inferredEl, forceUpdate: Sources.Count == 0);

            Sources.Add(src);
            Project.Sources.Add(src);
            ActiveSource = src;
            OnPropertyChanged(nameof(HasSources));
            LastErrorDetails = "";
            // Navigate directly into the Cut workspace for immediate embedded playback
            CurrentStage = WorkspaceStage.Cut;
            StatusBanner = Loc.F("Status.LoadedSource",
                src.DisplayName, src.ResolutionLabel, src.VideoCodecName.ToUpperInvariant(),
                src.FrameCount, EventName, BroadcastDate, ResolvedContainerExt);

            AutoSaveProjectSafe();
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.ImportFailed"], ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    private async Task LoadSourceVisualsAsync(EventSource src)
    {
        try
        {
            var wfTask = _sidecar.WaveformAsync(src.FilePath, src.WorkspaceDir, 900, src.VideoStreamIndex);
            var stripTask = _sidecar.FilmstripAsync(src.FilePath, src.WorkspaceDir, 14, 180, src.VideoStreamIndex);
            var kfTask = LoadKeyframesFromIndexAsync(src);
            var previewTask = ShouldShowNativeVideoHost ? Task.CompletedTask : RefreshExactFramePreviewAsync(0);
            await Task.WhenAll(wfTask, stripTask, kfTask, previewTask);

            if (!ReferenceEquals(ActiveSource, src)) return;

            var peaks = await wfTask;
            var tiles = await stripTask;

            var decodedItems = await Task.Run(() =>
            {
                var list = new List<FilmstripItemViewModel>(tiles.Count);
                foreach (var t in tiles)
                {
                    Bitmap? bmp = null;
                    if (!string.IsNullOrWhiteSpace(t.Path) && File.Exists(t.Path))
                    {
                        try { bmp = new Bitmap(t.Path); } catch { }
                    }
                    list.Add(new FilmstripItemViewModel { Frame = t.Frame, Seconds = t.Seconds, Thumbnail = bmp });
                }
                return list;
            });

            if (!ReferenceEquals(ActiveSource, src)) return;

            WaveformPeaks = peaks;
            UpdateVuMeterFromWaveform(CurrentFrame, src.FrameCount);
            FilmstripItems.Clear();
            foreach (var item in decodedItems)
                FilmstripItems.Add(item);
            OnPropertyChanged(nameof(HasFilmstripItems));
        }
        catch { /* Non-fatal background visual enrichment */ }
    }

    [RelayCommand]
    private void CancelAnalysis()
    {
        CancellationTokenSource? cts;
        lock (_ctsLock) { cts = _analysisCts; }
        SafeCancel(cts);
        StatusBanner = Loc["Status.AnalysisCancelled"];
    }

    [RelayCommand]
    private async Task AnalyzeActiveSourceAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile)
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }

        CancellationTokenSource? prevCts;
        var cts = new CancellationTokenSource();
        lock (_ctsLock)
        {
            prevCts = _analysisCts;
            _analysisCts = cts;
        }
        SafeCancel(prevCts);
        IsBusy = true;
        IsAnalyzing = true;
        AnalysisProgressPercent = 2.0;
        AnalysisPhaseLabel = Loc["Cut.AnalyzingInit"];
        AnalysisAccelBadge = PlayerCapabilities.HardwareApi;
        LiveDiscoveredCount = 0;
        AnalysisKeyframesDecoded = 0;
        AnalysisOcrLinesRead = 0;
        AnalysisLatestOcrText = "";
        AnalysisPreviewBitmap = null;
        var segmentsBackup = ActiveSource.Segments.Select(s => s.DeepClone()).ToList();
        var prevStatus = ActiveSource.AnalysisStatus;
        // Stay in / navigate smoothly to Cut workspace so user watches live progress & live discovered segments
        CurrentStage = WorkspaceStage.Cut;
        ActiveSource.AnalysisStatus = "analyzing";
        var evidenceTicks = new List<double>();
        StatusBanner = Loc.F("Status.Analyzing", ActiveSource.DisplayName);

        try
        {
            var preset = NormalizeProgramPreset(SelectedProgramPreset);
            var faceDbPath = File.Exists(DefaultFaceLibraryDbPath) ? DefaultFaceLibraryDbPath : null;
            using var det = await _sidecar.AnalyzeAsync(
                ActiveSource.FilePath,
                ActiveSource.WorkspaceDir,
                programPreset: preset,
                onProgress: ev => Dispatcher.UIThread.Post(() => UpdateLiveAnalysisTelemetry(ev, evidenceTicks)),
                videoStream: ActiveSource.VideoStreamIndex,
                faceLibraryPath: faceDbPath,
                ct: cts.Token);

            AnalysisProgressPercent = 99.0;
            using var draftDoc = await _sidecar.DraftAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, false, ActiveSource.VideoStreamIndex, cts.Token);
            var draftRoot = draftDoc.RootElement;
            var segments = JsonSerializer.Deserialize(
                draftRoot.GetProperty("segments").GetRawText(), AutoCutJsonContext.Default.ListSegmentItem) ?? new();
            var unresolved = JsonSerializer.Deserialize(
                draftRoot.GetProperty("unresolved_candidates").GetRawText(), AutoCutJsonContext.Default.ListDetectionCandidate) ?? new();

            PreserveLockedAndConfirmedMetadata(segmentsBackup, segments);
            CurrentUndoRedo.Record(segmentsBackup);
            ActiveSource.Segments = segments;
            ActiveSource.UnresolvedCandidates = unresolved;

            if (draftRoot.TryGetProperty("broadcast_prefix", out var bpEl) && !string.IsNullOrWhiteSpace(bpEl.GetString()))
                ActiveSource.BroadcastPrefix = bpEl.GetString()!;

            JsonElement? detInferred = det.RootElement.TryGetProperty("inferred_metadata", out var inf) ? inf : null;
            ApplyInferredSourceMetadata(ActiveSource, detInferred, forceUpdate: true);

            ActiveSource.AnalysisStatus = "analyzed";
            AnalysisProgressPercent = 100.0;
            RebuildSegmentViewModels();
            SelectAllStages();
            _ = LoadKeyframesFromIndexAsync(ActiveSource);
            OnPropertyChanged(nameof(CanUndo));
            OnPropertyChanged(nameof(CanRedo));
            OnPropertyChanged(nameof(TimelineSegments));
            RefreshFilenamePreviews();
            LastErrorDetails = "";
            AutoSaveProjectSafe();
            StatusBanner = Loc.F("Status.AnalysisComplete",
                EventName, BroadcastDate, segments.Count(s => s.Kind == "stage"),
                segments.Count(s => s.Kind == "mc"), unresolved.Count);
            if (det.RootElement.TryGetProperty("bml", out var bmlEl) &&
                bmlEl.ValueKind == JsonValueKind.Object &&
                bmlEl.TryGetProperty("is_isdb_ts", out var isdbEl) &&
                isdbEl.ValueKind == JsonValueKind.True)
            {
                var cueCount = bmlEl.TryGetProperty("cut_cue_count", out var ccEl) ? ccEl.GetInt32() : 0;
                var modCount = bmlEl.TryGetProperty("bml_module_count", out var mcEl) ? mcEl.GetInt32() : 0;
                var refined = bmlEl.TryGetProperty("refined_boundaries", out var rbEl) ? rbEl.GetInt32() : 0;
                var progTitle = bmlEl.TryGetProperty("program_title", out var ptEl) && ptEl.ValueKind == JsonValueKind.String
                    ? ptEl.GetString()
                    : null;
                var bmlNote = !string.IsNullOrWhiteSpace(progTitle)
                    ? $" · BML/EIT: {progTitle} ({modCount} mod, {cueCount} cue, {refined} snap)"
                    : $" · BML/EIT: {modCount} mod, {cueCount} cue, {refined} snap";
                StatusBanner += bmlNote;
            }
        }
        catch (OperationCanceledException)
        {
            if (ActiveSource is not null)
            {
                ActiveSource.Segments = segmentsBackup;
                ActiveSource.AnalysisStatus = prevStatus;
                LiveDiscoveredCount = 0;
                RebuildSegmentViewModels();
                OnPropertyChanged(nameof(TimelineSegments));
            }
            StatusBanner = Loc["Status.AnalysisCancelled"];
        }
        catch (Exception ex)
        {
            if (ActiveSource is not null)
            {
                ActiveSource.Segments = segmentsBackup;
                ActiveSource.AnalysisStatus = prevStatus;
                LiveDiscoveredCount = 0;
                RebuildSegmentViewModels();
                OnPropertyChanged(nameof(TimelineSegments));
            }
            RecordError(Loc["Status.AnalysisError"], ex);
        }
        finally
        {
            lock (_ctsLock)
            {
                if (ReferenceEquals(_analysisCts, cts))
                    _analysisCts = null;
            }
            cts.Dispose();
            IsBusy = false;
            IsAnalyzing = false;
            ActiveTaskPhase = "";
        }
    }

    private void UpdateLiveAnalysisTelemetry(ProgressEvent ev, List<double> evidenceTicks)
    {
        TryCollectEvidenceTicks(ev.RawJson, evidenceTicks);
        EvidenceTicksSeconds = evidenceTicks.ToArray();

        try
        {
            using var doc = JsonDocument.Parse(ev.RawJson);
            var root = doc.RootElement;
            if (root.TryGetProperty("percent", out var pEl) && pEl.TryGetDouble(out var pct))
                AnalysisProgressPercent = Math.Clamp(pct, AnalysisProgressPercent, 99.5);
            if (root.TryGetProperty("accel", out var accEl) && !string.IsNullOrWhiteSpace(accEl.GetString()))
                AnalysisAccelBadge = accEl.GetString()!;
            if (root.TryGetProperty("keyframes_decoded", out var kfEl) && kfEl.TryGetInt32(out var kfCount))
                AnalysisKeyframesDecoded = Math.Max(AnalysisKeyframesDecoded, kfCount);
            if (root.TryGetProperty("ocr_lines_read", out var ocrCountEl) && ocrCountEl.TryGetInt32(out var ocrLines))
                AnalysisOcrLinesRead = Math.Max(AnalysisOcrLinesRead, ocrLines);
            if (root.TryGetProperty("latest_ocr_text", out var ocrTextEl) && !string.IsNullOrWhiteSpace(ocrTextEl.GetString()))
                AnalysisLatestOcrText = ocrTextEl.GetString()!;

            if (root.TryGetProperty("preview_frame_path", out var pfEl))
            {
                var pPath = pfEl.GetString();
                var now = Environment.TickCount64;
                if (!string.IsNullOrWhiteSpace(pPath) && now - _lastPreviewLoadTicks >= 240 && File.Exists(pPath))
                {
                    _lastPreviewLoadTicks = now;
                    _ = LoadAnalysisPreviewAsync(pPath);
                }
            }

            var etaText = "";
            if (AnalysisProgressPercent is >= 8 and < 98 && ev.RunSeconds >= 1.5)
            {
                var rem = Math.Max(1.0, ev.RunSeconds * (100.0 - AnalysisProgressPercent) / AnalysisProgressPercent);
                etaText = rem >= 60 ? $" · ~{rem / 60.0:F1}m" : $" · ~{Math.Round(rem):0}s";
            }

            var localizedPhase = ev.Phase switch
            {
                "index" => Loc["Phase.Index"],
                "audio" => Loc["Phase.Audio"],
                "proxy" => Loc["Phase.Proxy"],
                "title_scan" => Loc["Phase.Visual"],
                "ocr" => Loc["Phase.Ocr"],
                "boundaries" => Loc["Phase.Boundaries"],
                _ => ev.Phase
            };
            AnalysisPhaseLabel = $"{localizedPhase}{etaText}";
            ActiveTaskPhase = $"{AnalysisPercentText} · {AnalysisPhaseLabel}";

            // Populate discovered segments LIVE on timeline & left list while recognition is still running!
            if (ActiveSource is not null &&
                root.TryGetProperty("partial_candidates", out var pcEl) &&
                pcEl.ValueKind == JsonValueKind.Array)
            {
                var liveList = new List<SegmentItem>();
                foreach (var c in pcEl.EnumerateArray())
                {
                    if (!c.TryGetProperty("suggested_start_frame", out var sfEl) || sfEl.ValueKind != JsonValueKind.Number) continue;
                    if (!c.TryGetProperty("suggested_end_frame", out var efEl) || efEl.ValueKind != JsonValueKind.Number) continue;
                    var sf = Math.Clamp(sfEl.GetInt32(), 0, Math.Max(0, ActiveSource.FrameCount - 1));
                    var ef = Math.Clamp(efEl.GetInt32(), sf + 1, Math.Max(1, ActiveSource.FrameCount));
                    liveList.Add(new SegmentItem
                    {
                        Id = c.TryGetProperty("id", out var idEl) ? idEl.GetString() ?? $"seg-{liveList.Count + 1:D2}" : $"seg-{liveList.Count + 1:D2}",
                        Kind = c.TryGetProperty("kind", out var kEl) ? kEl.GetString() ?? "stage" : "stage",
                        Title = c.TryGetProperty("title", out var tEl) && tEl.ValueKind == JsonValueKind.String ? tEl.GetString() : null,
                        Artist = c.TryGetProperty("artist", out var aEl) && aEl.ValueKind == JsonValueKind.String ? aEl.GetString() : null,
                        StartNote = c.TryGetProperty("start_note", out var snEl) && snEl.ValueKind == JsonValueKind.String ? snEl.GetString() : null,
                        EndNote = c.TryGetProperty("end_note", out var enEl) && enEl.ValueKind == JsonValueKind.String ? enEl.GetString() : null,
                        StartFrame = sf,
                        EndFrame = ef,
                        StartSeconds = TimelineOperations.FrameToSeconds(sf, ActiveSource.FrameCount, ActiveSource.DurationSeconds),
                        EndSeconds = TimelineOperations.FrameToSeconds(ef, ActiveSource.FrameCount, ActiveSource.DurationSeconds),
                        State = "needs_review"
                    });
                }
                if (liveList.Count > 0)
                {
                    LiveDiscoveredCount = liveList.Count;
                    ActiveSource.Segments = liveList;
                    _suppressJumpOnSegmentSelect = true;
                    try
                    {
                        RebuildSegmentViewModels();
                    }
                    finally
                    {
                        _suppressJumpOnSegmentSelect = false;
                    }
                    OnPropertyChanged(nameof(TimelineSegments));
                }
            }
        }
        catch
        {
            ActiveTaskPhase = $"{ev.Phase} · {ev.Status} ({ev.RunSeconds:F1}s)";
        }
    }

    private static void PreserveLockedAndConfirmedMetadata(
        IReadOnlyList<SegmentItem> previousSegments,
        IReadOnlyList<SegmentItem> newSegments)
    {
        var lockedOld = previousSegments
            .Where(s => string.Equals(s.State, "confirmed", StringComparison.OrdinalIgnoreCase)
                        || s.ManualLockedFields.Count > 0
                        || s.KindVerified || s.BoundaryVerified || s.IdentityVerified)
            .ToList();
        if (lockedOld.Count == 0)
            return;

        foreach (var older in lockedOld)
        {
            var oldLen = Math.Max(1, older.EndFrame - older.StartFrame);
            SegmentItem? bestMatch = null;
            var bestRatio = 0.0;
            foreach (var newer in newSegments)
            {
                var overlap = Math.Min(older.EndFrame, newer.EndFrame) - Math.Max(older.StartFrame, newer.StartFrame);
                if (overlap <= 0) continue;
                var newLen = Math.Max(1, newer.EndFrame - newer.StartFrame);
                var ratio = (double)overlap / Math.Min(oldLen, newLen);
                if (ratio >= 0.5 && ratio > bestRatio)
                {
                    bestRatio = ratio;
                    bestMatch = newer;
                }
            }
            if (bestMatch is null)
                continue;

            if (older.KindVerified || string.Equals(older.State, "confirmed", StringComparison.OrdinalIgnoreCase))
            {
                bestMatch.Kind = older.Kind;
                bestMatch.KindVerified = older.KindVerified;
            }
            if (!string.IsNullOrWhiteSpace(older.Artist))
                bestMatch.Artist = older.Artist;
            if (!string.IsNullOrWhiteSpace(older.ArtistAliases))
                bestMatch.ArtistAliases = older.ArtistAliases;
            if (!string.IsNullOrWhiteSpace(older.Title))
                bestMatch.Title = older.Title;
            if (!string.IsNullOrWhiteSpace(older.FilenameLabel))
                bestMatch.FilenameLabel = older.FilenameLabel;
            if (!string.IsNullOrWhiteSpace(older.Event))
                bestMatch.Event = older.Event;
            if (!string.IsNullOrWhiteSpace(older.Award))
                bestMatch.Award = older.Award;
            if (!string.IsNullOrWhiteSpace(older.Notes))
                bestMatch.Notes = older.Notes;
            bestMatch.BoundaryVerified = older.BoundaryVerified;
            bestMatch.IdentityVerified = older.IdentityVerified;
            bestMatch.IncludeAdjacentIntro = older.IncludeAdjacentIntro;
            bestMatch.PadBeforeSeconds = older.PadBeforeSeconds;
            bestMatch.PadAfterSeconds = older.PadAfterSeconds;
            if (string.Equals(older.State, "confirmed", StringComparison.OrdinalIgnoreCase))
                bestMatch.State = "confirmed";
            if (older.ManualLockedFields.Count > 0)
                bestMatch.ManualLockedFields = new List<string>(older.ManualLockedFields);
            if (older.Roles.Count > 0)
                bestMatch.Roles = older.Roles.Select(r => new ParticipantRole { Name = r.Name, Role = r.Role }).ToList();
            if (older.CustomMetadata.Count > 0)
                bestMatch.CustomMetadata = new Dictionary<string, string>(older.CustomMetadata);
            if (older.Chapters.Count > 0)
                bestMatch.Chapters = older.Chapters.Select(c => c.DeepClone()).ToList();
        }
    }

    [RelayCommand]
    private async Task OneClickAutoCutAsync()
    {
        // Keep user in the Cut workspace with live progress & live discovered segments instead of blindly jumping to Output!
        await AnalyzeActiveSourceAsync();
    }

    // --- Source Management Commands ---
    [RelayCommand]
    private void OpenSourceInCut(EventSource? source)
    {
        if (source is null) return;
        ActiveSource = source;
        CurrentStage = WorkspaceStage.Cut;
    }

    [RelayCommand]
    private void SetPrimarySource(EventSource? source)
    {
        if (source is null) return;
        var idx = Sources.IndexOf(source);
        if (idx > 0)
        {
            Sources.Move(idx, 0);
            Project.Sources = Sources.ToList();
        }
        ActiveSource = source;
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Status.SetPrimary", source.DisplayName);
    }

    [RelayCommand]
    private void RemoveSource(EventSource? source)
    {
        if (source is null) return;
        _undoBySource.Remove(source.Id);
        Sources.Remove(source);
        Project.Sources.Remove(source);
        if (ReferenceEquals(ActiveSource, source))
            ActiveSource = Sources.FirstOrDefault();
        OnPropertyChanged(nameof(HasSources));
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Status.RemovedSource", source.DisplayName);
    }

    // --- Pro Broadcast Playback & Frame-Exact Editing Commands ---
    [RelayCommand]
    private void TogglePlayPause()
    {
        if (ActiveSource is null || !HasLocalVideoFile) return;

        if (PlayerCapabilities.HardwareDecodeAvailable)
        {
            _player.TogglePlayPause();
            return;
        }

        // Software fallback playback timer when libmpv is absent
        if (IsPlaying)
        {
            StopFallbackPlayTimer();
            IsPlaying = false;
        }
        else
        {
            IsPlaying = true;
            _fallbackPlayTimer ??= new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
            _fallbackPlayTimer.Tick -= OnFallbackPlayTick;
            _fallbackPlayTimer.Tick += OnFallbackPlayTick;
            _fallbackPlayTimer.Start();
        }
    }

    [RelayCommand]
    private void PausePlayback()
    {
        if (ActiveSource is null || !HasLocalVideoFile) return;
        StopFallbackPlayTimer();
        _player.Pause();
        IsPlaying = false;
    }

    public void PlaySegment(SegmentRowViewModel? row)
    {
        if (row is null || ActiveSource is null) return;
        SelectedSegment = row;
        JumpToFrame(row.StartFrame);
        if (HasLocalVideoFile && PlayerCapabilities.HardwareDecodeAvailable)
            _player.Play();
        else if (!IsPlaying)
            TogglePlayPause();
    }

    public bool TryQuickSaveProject()
    {
        if (string.IsNullOrWhiteSpace(_projectFilePath))
            return false;
        SaveProjectTo(_projectFilePath);
        return true;
    }

    private void OnFallbackPlayTick(object? sender, EventArgs e)
    {
        if (ActiveSource is null || !IsPlaying)
        {
            StopFallbackPlayTimer();
            return;
        }
        var fps = ActiveSource.DurationSeconds > 0 ? ActiveSource.FrameCount / ActiveSource.DurationSeconds : 30.0;
        var next = CurrentFrame + Math.Max(1, (int)Math.Round(fps * 0.25));
        if (next >= ActiveSource.FrameCount)
        {
            StopFallbackPlayTimer();
            IsPlaying = false;
            return;
        }
        JumpToFrame(next);
    }

    private void StopFallbackPlayTimer()
    {
        if (_fallbackPlayTimer is not null)
        {
            _fallbackPlayTimer.Stop();
            _fallbackPlayTimer.Tick -= OnFallbackPlayTick;
        }
    }

    [RelayCommand]
    private void CycleShuttleForward()
    {
        if (ActiveSource is null || !HasLocalVideoFile) return;
        if (!IsPlaying)
        {
            SelectedPlaybackSpeed = "1.0x";
            TogglePlayPause();
            return;
        }
        SelectedPlaybackSpeed = SelectedPlaybackSpeed switch
        {
            "1.0x" => "1.5x",
            "1.5x" => "2.0x",
            _ => "1.0x"
        };
    }

    [RelayCommand] private void ToggleMute() => IsMuted = !IsMuted;
    [RelayCommand] private void ToggleMetadataDrawer() => IsMetadataDrawerOpen = !IsMetadataDrawerOpen;
    [RelayCommand]
    private void SetFrameAccurateMode(string mode)
    {
        IsFrameAccurateCut = mode == "exact";
        if (!IsFrameAccurateCut)
        {
            SelectedVideoCodec = "stream-copy";
        }
        else if (SelectedVideoCodec == "stream-copy")
        {
            SelectedVideoCodec = ActiveSource?.VideoCodecName?.Equals("mpeg2video", StringComparison.OrdinalIgnoreCase) == true
                ? "mpeg2-smart"
                : (ActiveSource?.VideoCodecName?.Equals("hevc", StringComparison.OrdinalIgnoreCase) == true
                    ? "hevc-smart"
                    : "hevc-hw");
        }
    }
    [RelayCommand] private void SetContainer(string ext) => OutputContainer = ext;
    [RelayCommand] private void SetAudioCodec(string codec) => SelectedAudioCodec = codec;
    [RelayCommand] private void ZoomIn() => ZoomLevel = Math.Clamp(ZoomLevel * 1.4, 1.0, 32.0);
    [RelayCommand] private void ZoomOut() => ZoomLevel = Math.Clamp(ZoomLevel / 1.4, 1.0, 32.0);
    [RelayCommand] private void ZoomToFit() => ZoomLevel = 1.0;

    [RelayCommand]
    private void SeekKeyframe(string dirStr)
    {
        if (ActiveSource is null || !int.TryParse(dirStr, out var dir)) return;
        StopFallbackPlayTimer();
        if (PlayerCapabilities.HardwareDecodeAvailable)
        {
            _player.SeekKeyframe(dir);
            return;
        }
        var fps = ActiveSource.DurationSeconds > 0 ? ActiveSource.FrameCount / ActiveSource.DurationSeconds : 30.0;
        JumpToFrame(Math.Clamp(CurrentFrame + dir * (int)Math.Round(fps * 2.0), 0, Math.Max(0, ActiveSource.FrameCount - 1)));
    }

    [RelayCommand]
    private void JumpPrevSegment()
    {
        if (AllSegments.Count == 0) return;
        var idx = SelectedSegment is null ? 0 : AllSegments.IndexOf(SelectedSegment);
        SelectedSegment = idx > 0 ? AllSegments[idx - 1] : AllSegments[^1];
    }

    [RelayCommand]
    private void JumpNextSegment()
    {
        if (AllSegments.Count == 0) return;
        var idx = SelectedSegment is null ? -1 : AllSegments.IndexOf(SelectedSegment);
        SelectedSegment = idx >= 0 && idx < AllSegments.Count - 1 ? AllSegments[idx + 1] : AllSegments[0];
    }

    [RelayCommand]
    private async Task CaptureSnapshotAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile) return;
        try
        {
            if (!TryEnsureOutputDirectory(out var outDir)) return;
            var outPng = Path.Combine(outDir, $"{Path.GetFileNameWithoutExtension(ActiveSource.FilePath)}-f{CurrentFrame}.png");
            if (PlayerCapabilities.HardwareDecodeAvailable && _player.IsHardwareActive)
            {
                _player.CaptureSnapshot(outPng);
            }
            else
            {
                var res = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, CurrentFrame, 1920, AutoDeinterlace, ActiveSource.VideoStreamIndex);
                if (res is not null)
                    await File.WriteAllBytesAsync(outPng, res.Value.PngBytes);
            }
            StatusBanner = Loc.F("Status.SnapshotSaved", Path.GetFileName(outPng));
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.SnapshotFailed"], ex);
        }
    }

    [RelayCommand]
    private void StepFrame(string deltaStr)
    {
        if (ActiveSource is null || !int.TryParse(deltaStr, out var delta))
            return;
        StopFallbackPlayTimer();
        _player.Pause();
        if (PlayerCapabilities.HardwareDecodeAvailable && _player.IsHardwareActive && Math.Abs(delta) == 1)
        {
            _player.StepFrames(delta);
            CurrentFrame = Math.Clamp(CurrentFrame + delta, 0, Math.Max(0, ActiveSource.FrameCount - 1));
            return;
        }
        JumpToFrame(Math.Clamp(CurrentFrame + delta, 0, Math.Max(0, ActiveSource.FrameCount - 1)));
    }

    [RelayCommand]
    private void StepSeconds(string deltaSecStr)
    {
        if (ActiveSource is null || !double.TryParse(deltaSecStr, CultureInfo.InvariantCulture, out var deltaSec))
            return;
        StopFallbackPlayTimer();
        _player.Pause();
        var fps = ActiveSource.DurationSeconds > 0 ? ActiveSource.FrameCount / ActiveSource.DurationSeconds : 30.0;
        var deltaFrames = (int)Math.Round(deltaSec * fps);
        JumpToFrame(Math.Clamp(CurrentFrame + deltaFrames, 0, Math.Max(0, ActiveSource.FrameCount - 1)));
    }

    [RelayCommand]
    private void JumpToInPoint()
    {
        if (SelectedSegment is not null)
            JumpToFrame(SelectedSegment.StartFrame);
    }

    [RelayCommand]
    private void JumpToOutPoint()
    {
        if (SelectedSegment is not null)
            JumpToFrame(Math.Max(SelectedSegment.StartFrame, SelectedSegment.EndFrame - 1));
    }

    [RelayCommand]
    private void JumpToFilmstripFrame(int frame) => JumpToFrame(frame);

    public void SeekSeconds(double seconds)
    {
        if (ActiveSource is null || ActiveSource.FrameCount <= 0)
            return;
        var dur = Math.Max(0.001, ActiveSource.DurationSeconds);
        var ratio = Math.Clamp(seconds / dur, 0.0, 1.0);
        var frame = (int)Math.Round(ratio * Math.Max(0, ActiveSource.FrameCount - 1));
        JumpToFrame(frame);
    }

    public void JumpToFrame(int frame)
    {
        if (ActiveSource is null)
            return;
        var clamped = Math.Clamp(frame, 0, Math.Max(0, ActiveSource.FrameCount - 1));
        CurrentFrame = clamped;
        var sec = TimelineOperations.FrameToSeconds(clamped, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
        _player.SeekSeconds(sec);
        // Only spawn Python FFmpeg preview subprocess when libmpv hardware playback is NOT active!
        if (!ShouldShowNativeVideoHost)
            _ = RefreshExactFramePreviewAsync(clamped);
    }

    public async Task RefreshExactFramePreviewAsync(int frame)
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
            return;
        try
        {
            var res = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, frame, 960, AutoDeinterlace, ActiveSource.VideoStreamIndex);
            if (res is null) return;
            var bmp = await Task.Run(() =>
            {
                using var ms = new MemoryStream(res.Value.PngBytes);
                return new Bitmap(ms);
            });
            CurrentFrameBitmap = bmp;
        }
        catch { }
    }

    [RelayCommand]
    private async Task VerifyCutBoundaryFramesAsync()
    {
        if (ActiveSource is null || SelectedSegment is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
            return;
        var lastKept = Math.Max(0, SelectedSegment.EndFrame - 1);
        var firstExcluded = Math.Min(ActiveSource.FrameCount - 1, SelectedSegment.EndFrame);
        try
        {
            var kept = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, lastKept, 480, AutoDeinterlace, ActiveSource.VideoStreamIndex);
            var excl = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, firstExcluded, 480, AutoDeinterlace, ActiveSource.VideoStreamIndex);
            if (kept is not null)
                CutLastKeptBitmap = await Task.Run(() => { using var ms = new MemoryStream(kept.Value.PngBytes); return new Bitmap(ms); });
            if (excl is not null)
                CutFirstExcludedBitmap = await Task.Run(() => { using var ms = new MemoryStream(excl.Value.PngBytes); return new Bitmap(ms); });
            StatusBanner = Loc.F("Status.BoundaryCheckDone", lastKept, firstExcluded);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.BoundaryCheckError"], ex);
        }
    }

    [RelayCommand]
    private void CloseBoundaryPreview()
    {
        CutLastKeptBitmap = null;
        CutFirstExcludedBitmap = null;
    }

    [RelayCommand]
    private void SetInPoint()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        var targetId = SelectedSegment.Id;
        var promoteToStage = string.Equals(SelectedSegment.Kind, "unclassified", StringComparison.OrdinalIgnoreCase);
        ApplyTimelineEdit(segs =>
        {
            var updated = TimelineOperations.SetSegmentInPoint(segs, targetId, CurrentFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
            if (promoteToStage)
            {
                var item = updated.FirstOrDefault(s => s.Id == targetId);
                if (item is not null && item.StartFrame == CurrentFrame)
                    item.Kind = "stage";
            }
            return updated;
        }, keepSelectedId: targetId, autoSelectKeptId: promoteToStage ? targetId : null);
    }

    [RelayCommand]
    private void SetOutPoint()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        var targetId = SelectedSegment.Id;
        var promoteToStage = string.Equals(SelectedSegment.Kind, "unclassified", StringComparison.OrdinalIgnoreCase);
        ApplyTimelineEdit(segs =>
        {
            var updated = TimelineOperations.SetSegmentOutPoint(segs, targetId, CurrentFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
            if (promoteToStage)
            {
                var item = updated.FirstOrDefault(s => s.Id == targetId);
                if (item is not null && item.EndFrame == CurrentFrame)
                    item.Kind = "stage";
            }
            return updated;
        }, keepSelectedId: targetId, autoSelectKeptId: promoteToStage ? targetId : null);
    }

    [RelayCommand]
    private void SplitAtPlayhead()
    {
        if (ActiveSource is null) return;
        ApplyTimelineEdit(segs => TimelineOperations.SplitAtFrame(segs, CurrentFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds));
    }

    [RelayCommand]
    private void MergeWithPrevious()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        var targetId = SelectedSegment.Id;
        ApplyTimelineEdit(segs => TimelineOperations.MergeWithPrevious(segs, targetId));
    }

    [RelayCommand]
    private void MergeWithNext()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        var targetId = SelectedSegment.Id;
        ApplyTimelineEdit(segs => TimelineOperations.MergeWithNext(segs, targetId), keepSelectedId: targetId);
    }

    [RelayCommand]
    private void PlaySelectedSegment()
    {
        if (SelectedSegment is not null)
            PlaySegment(SelectedSegment);
    }

    [RelayCommand]
    private void ToggleKeepSelected()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        SelectedSegment.IsSelectedForExport = !SelectedSegment.IsSelectedForExport;
        SelectedSegment.SyncBackToModel();
        SyncSelectionCounts();
        RefreshFilenamePreviews();
        OnPropertyChanged(nameof(IsSelectedKept));
        OnPropertyChanged(nameof(TimelineSegments));
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void MarkSelectedAsSkip()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        // 1st action on a kept clip: cleanly exclude from export WITHOUT mislabeling it as an "ad"
        if (SelectedSegment.IsSelectedForExport && !string.Equals(SelectedSegment.Kind, "unclassified", StringComparison.OrdinalIgnoreCase))
        {
            CurrentUndoRedo.Record(ActiveSource.Segments);
            SelectedSegment.IsSelectedForExport = false;
            SelectedSegment.SyncBackToModel();
            SyncSelectionCounts();
            RefreshFilenamePreviews();
            OnPropertyChanged(nameof(CanUndo));
            OnPropertyChanged(nameof(CanRedo));
            OnPropertyChanged(nameof(IsSelectedKept));
            OnPropertyChanged(nameof(TimelineSegments));
            AutoSaveProjectSafe();
            StatusBanner = Loc.F("Status.ExcludedSegment", SelectedSegment.DisplayTitle);
            return;
        }

        // 2nd action (already excluded / unclassified) when >1 segment exists: dissolve the cut cleanly into its neighbor
        if (AllSegments.Count > 1)
        {
            var removedTitle = SelectedSegment.DisplayTitle;
            var removeId = SelectedSegment.Id;
            var remainId = "";
            ApplyTimelineEdit(segs =>
            {
                var (next, rem) = TimelineOperations.DissolveSegment(segs, removeId);
                remainId = rem;
                return next;
            });
            if (!string.IsNullOrEmpty(remainId))
            {
                var remRow = AllSegments.FirstOrDefault(s => s.Id == remainId);
                if (remRow is not null)
                {
                    _suppressJumpOnSegmentSelect = true;
                    try { SelectedSegment = remRow; }
                    finally { _suppressJumpOnSegmentSelect = false; }
                }
            }
            StatusBanner = Loc.F("Status.DissolvedSegment", removedTitle);
            return;
        }

        StatusBanner = Loc.F("Status.MarkedAsSkip", SelectedSegment.DisplayTitle);
    }

    [RelayCommand]
    private async Task ExportSelectedSegmentNowAsync()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        try
        {
            SyncAudioTracksToSource();
            if (!TryEnsureOutputDirectory(out var outDir))
                return;
            var row = SelectedSegment;
            row.SyncBackToModel();
            var (fname, _) = NamingEngine.Render(
                ActiveSource, row.Model, SelectedVideoCodec, SelectedAudioCodec,
                FilenameTemplate, BroadcastDate, ReleaseTag, EventName, OutputContainer);
            var outPath = ResolveUniqueOutputPath(outDir, fname);
            ExportQueue.Add(new ExportQueueItem
            {
                SourceId = ActiveSource.Id,
                SourcePath = ActiveSource.FilePath,
                SourceFingerprint = ActiveSource.SourceFingerprint,
                WorkspaceDir = ActiveSource.WorkspaceDir,
                ClipId = row.Id,
                Kind = row.Kind,
                Unit = "segment",
                DisplayName = row.DisplayTitle,
                OutputPath = outPath,
                Codec = SelectedVideoCodec,
                AudioCodec = SelectedAudioCodec,
                Container = OutputContainer,
                AudioStreams = new List<int>(ActiveSource.SelectedAudioStreams),
                StartFrame = row.StartFrame,
                EndFrame = row.EndFrame,
                GenerateCollage = AutoGenerateCollage,
                CollageGrid = CollageGrid,
                CollageTheme = CollageTheme,
                FilenameTemplate = string.IsNullOrWhiteSpace(FilenameTemplate) ? null : FilenameTemplate,
                ReleaseTag = string.IsNullOrWhiteSpace(ReleaseTag) ? null : ReleaseTag,
                DateOverride = string.IsNullOrWhiteSpace(BroadcastDate) ? null : BroadcastDate
            });
            Project.ExportQueue = ExportQueue.ToList();
            AutoSaveProjectSafe();
            IsExportQueueTab = true;
            CurrentStage = WorkspaceStage.OutputSetup;
            await StartExportQueueAsync();
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private void SetSelectedKind(string? kind)
    {
        if (ActiveSource is null || SelectedSegment is null || string.IsNullOrWhiteSpace(kind)) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        var norm = kind.Trim().ToLowerInvariant();
        SelectedSegment.Kind = norm;
        SelectedSegment.KindVerified = true;
        SelectedSegment.IsSelectedForExport = norm is not ("ad" or "unclassified");
        SelectedSegment.SyncBackToModel();
        RaiseSelectedKindPropertiesChanged();
        SyncSelectionCounts();
        RefreshFilenamePreviews();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void AddSegmentAtPlayhead()
    {
        if (ActiveSource is null || ActiveSource.FrameCount <= 1) return;
        var fps = ActiveSource.DurationSeconds > 0 ? ActiveSource.FrameCount / ActiveSource.DurationSeconds : 30.0;
        var defaultLen = Math.Clamp((int)Math.Round(fps * 30.0), 1, Math.Max(2, ActiveSource.FrameCount / 4));
        var createdId = "";
        ApplyTimelineEdit(segs =>
        {
            var res = TimelineOperations.CarveSegmentAtFrame(
                segs, CurrentFrame, defaultLen, ActiveSource.FrameCount, ActiveSource.DurationSeconds, "stage");
            createdId = res.CreatedId;
            return res.Segments;
        });
        if (!string.IsNullOrEmpty(createdId))
        {
            var row = AllSegments.FirstOrDefault(s => s.Id == createdId);
            if (row is not null)
            {
                row.IsSelectedForExport = true;
                _suppressJumpOnSegmentSelect = true;
                try { SelectedSegment = row; }
                finally { _suppressJumpOnSegmentSelect = false; }
                SyncSelectionCounts();
            }
        }
    }

    public void TrimSegmentEdge(string segmentId, bool isStartEdge, int targetFrame, bool isCommit)
    {
        if (ActiveSource is null || string.IsNullOrWhiteSpace(segmentId)) return;
        if (!_edgeTrimUndoRecorded)
        {
            CurrentUndoRedo.Record(ActiveSource.Segments);
            _edgeTrimUndoRecorded = true;
        }

        ActiveSource.Segments = isStartEdge
            ? TimelineOperations.SetSegmentInPoint(ActiveSource.Segments, segmentId, targetFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds)
            : TimelineOperations.SetSegmentOutPoint(ActiveSource.Segments, segmentId, targetFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds);

        _suppressJumpOnSegmentSelect = true;
        try
        {
            RebuildSegmentViewModels();
            var target = AllSegments.FirstOrDefault(s => s.Id == segmentId);
            if (target is not null)
                SelectedSegment = target;
        }
        finally
        {
            _suppressJumpOnSegmentSelect = false;
        }

        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        OnPropertyChanged(nameof(SelectedSegmentInTimecode));
        OnPropertyChanged(nameof(SelectedSegmentOutTimecode));
        OnPropertyChanged(nameof(SelectedSegmentDurationText));

        var previewFrame = Math.Clamp(targetFrame, 0, Math.Max(0, ActiveSource.FrameCount - 1));
        var sec = TimelineOperations.FrameToSeconds(previewFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
        CurrentFrame = previewFrame;
        _player.SeekSeconds(sec);

        if (isCommit)
        {
            _edgeTrimUndoRecorded = false;
            RefreshFilenamePreviews();
            AutoSaveProjectSafe();
        }
    }

    private void RaiseSelectedKindPropertiesChanged()
    {
        OnPropertyChanged(nameof(IsSelectedKindStage));
        OnPropertyChanged(nameof(IsSelectedKindMc));
        OnPropertyChanged(nameof(IsSelectedKindAward));
        OnPropertyChanged(nameof(IsSelectedKindEncore));
        OnPropertyChanged(nameof(IsSelectedKindVcr));
        OnPropertyChanged(nameof(IsSelectedKindAd));
    }

    // --- Full PRD Metadata, Chapters, Roles, Custom Container Tags ---
    [RelayCommand]
    private void SetChapterStartToPlayhead(ChapterItem? chapter)
    {
        if (ActiveSource is null || SelectedSegment is null || chapter is null) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        var s = Math.Clamp(CurrentFrame, SelectedSegment.StartFrame, Math.Max(SelectedSegment.StartFrame, chapter.EndFrame - 1));
        chapter.StartFrame = s;
        chapter.StartSeconds = TimelineOperations.FrameToSeconds(s, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
        SelectedSegment.SyncBackToModel();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void SetChapterEndToPlayhead(ChapterItem? chapter)
    {
        if (ActiveSource is null || SelectedSegment is null || chapter is null) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        var e = Math.Clamp(CurrentFrame, Math.Min(SelectedSegment.EndFrame, chapter.StartFrame + 1), SelectedSegment.EndFrame);
        chapter.EndFrame = e;
        chapter.EndSeconds = TimelineOperations.FrameToSeconds(e, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
        SelectedSegment.SyncBackToModel();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        AutoSaveProjectSafe();
    }
    [RelayCommand]
    private void AddChapterToSelected()
    {
        if (ActiveSource is null || SelectedSegment is null) return;
        var s = Math.Clamp(CurrentFrame, SelectedSegment.StartFrame, Math.Max(SelectedSegment.StartFrame, SelectedSegment.EndFrame - 2));
        var e = SelectedSegment.EndFrame;
        ApplyTimelineEdit(segs => TimelineOperations.AddChapter(
            segs, SelectedSegment.Id, s, e, NewChapterKind,
            string.IsNullOrWhiteSpace(NewChapterTitle) ? $"{NewChapterKind}-{SelectedSegment.Chapters.Count + 1:D2}" : NewChapterTitle.Trim(),
            ActiveSource.FrameCount, ActiveSource.DurationSeconds));
        NewChapterTitle = "";
    }

    [RelayCommand]
    private void DeleteChapter(ChapterItem? chapter)
    {
        if (ActiveSource is null || SelectedSegment is null || chapter is null) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        SelectedSegment.Chapters.Remove(chapter);
        SelectedSegment.SyncBackToModel();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void JumpToChapter(ChapterItem? chapter)
    {
        if (chapter is not null)
            JumpToFrame(chapter.StartFrame);
    }

    [RelayCommand]
    private void AddParticipantRole()
    {
        if (SelectedSegment is null || string.IsNullOrWhiteSpace(NewRoleName)) return;
        SelectedSegment.Roles.Add(new ParticipantRole { Name = NewRoleName.Trim(), Role = NewRoleType });
        SelectedSegment.SyncBackToModel();
        NewRoleName = "";
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void RemoveParticipantRole(ParticipantRole? role)
    {
        if (SelectedSegment is null || role is null) return;
        SelectedSegment.Roles.Remove(role);
        SelectedSegment.SyncBackToModel();
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void AddCustomMetadataTag()
    {
        if (SelectedSegment is null || string.IsNullOrWhiteSpace(NewTagKey) || string.IsNullOrWhiteSpace(NewTagValue)) return;
        var key = NewTagKey.Trim();
        var existing = SelectedSegment.CustomMetadataEntries.FirstOrDefault(e => e.Key.Equals(key, StringComparison.OrdinalIgnoreCase));
        if (existing is not null)
            existing.Value = NewTagValue.Trim();
        else
            SelectedSegment.CustomMetadataEntries.Add(new MetadataTagItem { Key = key, Value = NewTagValue.Trim() });
        SelectedSegment.SyncBackToModel();
        NewTagKey = "";
        NewTagValue = "";
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void RemoveCustomMetadataTag(MetadataTagItem? tag)
    {
        if (SelectedSegment is null || tag is null) return;
        SelectedSegment.CustomMetadataEntries.Remove(tag);
        SelectedSegment.SyncBackToModel();
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void ApplyEventMetadataToAllSegments()
    {
        if (ActiveSource is null || AllSegments.Count == 0) return;
        foreach (var row in AllSegments)
        {
            row.EventName = EventName;
            row.SyncBackToModel();
        }
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Status.AppliedEventAll", EventName, AllSegments.Count);
    }

    [RelayCommand]
    private void ConfirmSelectedSegment()
    {
        if (SelectedSegment is null) return;
        SelectedSegment.KindVerified = true;
        SelectedSegment.BoundaryVerified = true;
        SelectedSegment.IdentityVerified = true;
        SelectedSegment.State = "confirmed";
        SelectedSegment.SyncBackToModel();
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Status.ConfirmedSegment", SelectedSegment.DisplayTitle);
    }

    [RelayCommand]
    private void ToggleLoop()
    {
        IsLooping = !IsLooping;
        if (IsLooping && SelectedSegment is not null)
            _player.SetLoopRange(SelectedSegment.StartSeconds, SelectedSegment.EndSeconds);
        else
            _player.SetLoopRange(null, null);
    }

    [RelayCommand]
    private void JumpNextNeedsReview()
    {
        var list = AllSegments.Where(s => !s.IsConfirmed && s.Kind != "unclassified").ToList();
        if (list.Count == 0) return;
        var next = list.FirstOrDefault(s => s.StartFrame > CurrentFrame) ?? list[0];
        SelectedSegment = next;
    }

    [RelayCommand]
    private void JumpPrevNeedsReview()
    {
        var list = AllSegments.Where(s => !s.IsConfirmed && s.Kind != "unclassified").ToList();
        if (list.Count == 0) return;
        var prev = list.LastOrDefault(s => s.StartFrame < CurrentFrame) ?? list[^1];
        SelectedSegment = prev;
    }

    [RelayCommand]
    private void Undo()
    {
        if (ActiveSource is null) return;
        var prev = CurrentUndoRedo.Undo(ActiveSource.Segments);
        if (prev is null) return;
        ActiveSource.Segments = prev;
        RebuildSegmentViewModels();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        OnPropertyChanged(nameof(SelectedSegmentInTimecode));
        OnPropertyChanged(nameof(SelectedSegmentOutTimecode));
        OnPropertyChanged(nameof(SelectedSegmentDurationText));
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void Redo()
    {
        if (ActiveSource is null) return;
        var next = CurrentUndoRedo.Redo(ActiveSource.Segments);
        if (next is null) return;
        ActiveSource.Segments = next;
        RebuildSegmentViewModels();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        OnPropertyChanged(nameof(SelectedSegmentInTimecode));
        OnPropertyChanged(nameof(SelectedSegmentOutTimecode));
        OnPropertyChanged(nameof(SelectedSegmentDurationText));
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
    }

    // --- Audio Track Manager ---
    [RelayCommand]
    private void MoveAudioTrackUp(AudioStreamInfo? track)
    {
        if (track is null || ActiveSource is null) return;
        var idx = ActiveAudioStreams.IndexOf(track);
        if (idx <= 0) return;
        ActiveAudioStreams.Move(idx, idx - 1);
        SyncAudioTracksToSource();
    }

    [RelayCommand]
    private void MoveAudioTrackDown(AudioStreamInfo? track)
    {
        if (track is null || ActiveSource is null) return;
        var idx = ActiveAudioStreams.IndexOf(track);
        if (idx < 0 || idx >= ActiveAudioStreams.Count - 1) return;
        ActiveAudioStreams.Move(idx, idx + 1);
        SyncAudioTracksToSource();
    }

    public void SyncAudioTracksToSource()
    {
        if (ActiveSource is null) return;
        ActiveSource.AudioStreams = ActiveAudioStreams.ToList();
        ActiveSource.SelectedAudioStreams = ActiveAudioStreams.Where(a => a.Enabled).Select(a => a.Index).ToList();
    }

    private void RebuildAudioStreamsView()
    {
        ActiveAudioStreams.Clear();
        if (ActiveSource is null)
        {
            SelectedPreviewAudioTrack = null;
            return;
        }
        foreach (var track in ActiveSource.AudioStreams)
            ActiveAudioStreams.Add(track);
        SelectedPreviewAudioTrack = ActiveAudioStreams.FirstOrDefault(a => a.Enabled) ?? ActiveAudioStreams.FirstOrDefault();
    }

    // --- Selection, Output Setup, Render Analyzer & Queue ---
    [RelayCommand]
    private void SelectAllStages()
    {
        if (ActiveSource is null) return;
        var ids = TimelineOperations.SelectAllStagesIds(ActiveSource.Segments, true, false).ToHashSet();
        foreach (var row in AllSegments)
            row.IsSelectedForExport = ids.Contains(row.Id);
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void SelectAllMc()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = string.Equals(row.Kind, "mc", StringComparison.OrdinalIgnoreCase);
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void SelectAllAwards()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = string.Equals(row.Kind, "award", StringComparison.OrdinalIgnoreCase);
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void SelectAllEncores()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = string.Equals(row.Kind, "encore", StringComparison.OrdinalIgnoreCase);
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void SelectAllSegments()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = true;
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void InvertSegmentSelection()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = !row.IsSelectedForExport;
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void SkipSelectedSegments()
    {
        if (ActiveSource is null) return;
        var selectedRows = AllSegments.Where(r => r.IsSelectedForExport).ToList();
        if (selectedRows.Count == 0)
        {
            StatusBanner = Loc["Status.SelectSegmentFirst"];
            return;
        }
        CurrentUndoRedo.Record(ActiveSource.Segments);
        foreach (var row in selectedRows)
        {
            row.Kind = "ad";
            row.IsSelectedForExport = false;
            row.SyncBackToModel();
        }
        RaiseSelectedKindPropertiesChanged();
        SyncSelectionCounts();
        RefreshFilenamePreviews();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void SelectNone()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = false;
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void ToggleSelectVisibleSegments()
    {
        if (FilteredSegments.Count == 0) return;
        var selectAll = !FilteredSegments.All(r => r.IsSelectedForExport);
        foreach (var row in FilteredSegments)
            row.IsSelectedForExport = selectAll;
        SyncSelectionCounts();
        RefreshFilenamePreviews();
    }

    [RelayCommand]
    private void JumpToClipById(string? clipId)
    {
        if (string.IsNullOrWhiteSpace(clipId)) return;
        SelectSegmentById(clipId);
        CurrentStage = WorkspaceStage.Cut;
    }

    [RelayCommand]
    private void InsertNamingToken(string token)
    {
        FilenameTemplate = string.IsNullOrEmpty(FilenameTemplate) ? token : $"{FilenameTemplate} {token}";
    }

    [RelayCommand]
    private async Task RunPreflightAsync()
    {
        if (ActiveSource is null) return;
        SyncAudioTracksToSource();
        var selected = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Model).ToList();
        if (selected.Count == 0)
        {
            PreflightSummary = Loc["Status.SelectSegmentFirst"];
            return;
        }

        RefreshFilenamePreviews();
        if (!HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            PreflightSummary = Loc.F("Status.PreflightLocalMissing", selected.Count, ResolvedContainerHint);
            return;
        }

        IsBusy = true;
        try
        {
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);

            List<string> kinds;
            List<string> ids;
            if (string.Equals(ExportUnit, "chapter", StringComparison.OrdinalIgnoreCase))
            {
                var chapters = selected.SelectMany(s => s.Chapters).ToList();
                if (chapters.Count == 0)
                {
                    PreflightSummary = Loc["Status.SelectSegmentFirst"];
                    return;
                }
                kinds = chapters.Select(c => c.Kind).Where(k => !string.IsNullOrWhiteSpace(k)).Distinct().ToList();
                ids = chapters.Select(c => c.Id).Where(id => !string.IsNullOrWhiteSpace(id)).ToList();
            }
            else
            {
                kinds = selected.Select(s => s.Kind).Distinct().ToList();
                ids = selected.Select(s => s.Id).ToList();
            }

            var jobs = await _sidecar.PlanAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, OutputDirectory,
                kinds, ids, SelectedVideoCodec, SelectedAudioCodec,
                ActiveSource.SelectedAudioStreams, ActiveSource.NoAudio, ExportUnit,
                string.IsNullOrWhiteSpace(FilenameTemplate) ? null : FilenameTemplate,
                string.IsNullOrWhiteSpace(BroadcastDate) ? null : BroadcastDate,
                string.IsNullOrWhiteSpace(ReleaseTag) ? null : ReleaseTag,
                ActiveSource.VideoStreamIndex,
                OutputContainer);

            PlannedJobs.Clear();
            foreach (var job in jobs)
                PlannedJobs.Add(job);
            if (jobs.Count > 0)
                ActiveRenderRanges = jobs[0].VideoRanges;
            PreflightSummary = Loc.F("Status.PreflightOk", jobs.Count, SelectedVideoCodec, SelectedAudioCodec, ResolvedContainerExt);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.PreflightFailed"], ex);
            PreflightSummary = $"{Loc["Status.PreflightFailed"]}: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    [RelayCommand]
    private void SetExportRightTab(string tab) =>
        IsExportQueueTab = string.Equals(tab, "queue", StringComparison.OrdinalIgnoreCase);

    [RelayCommand]
    private void EnqueueOnly()
    {
        if (!AddSelectedToQueue()) return;
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Output.AddedToQueue", TotalSelectedExportCount);
        IsExportQueueTab = true;
        CurrentStage = WorkspaceStage.OutputSetup;
    }

    [RelayCommand]
    private async Task EnqueueAndStartExportAsync()
    {
        try
        {
            if (!AddSelectedToQueue()) return;
            AutoSaveProjectSafe();
            IsExportQueueTab = true;
            CurrentStage = WorkspaceStage.OutputSetup;
            await StartExportQueueAsync();
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private async Task MergeAllMcNowAsync()
    {
        if (ActiveSource is null) return;
        try
        {
            var mcRows = AllSegments
                .Where(s => string.Equals(s.Kind, "mc", StringComparison.OrdinalIgnoreCase))
                .OrderBy(s => s.StartFrame)
                .ToList();
            if (mcRows.Count == 0)
            {
                StatusBanner = Loc["Status.NoMcSegments"];
                return;
            }
            await EnqueueMergedAndStartAsync(mcRows, Loc["Merge.Mc"], "mc");
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private async Task MergeSelectedNowAsync()
    {
        if (ActiveSource is null) return;
        try
        {
            var rows = AllSegments
                .Where(s => s.IsSelectedForExport)
                .OrderBy(s => s.StartFrame)
                .ToList();
            if (rows.Count == 0)
            {
                StatusBanner = Loc["Status.SelectSegmentFirst"];
                return;
            }
            var kinds = rows.Select(r => (r.Kind ?? "merged").ToLowerInvariant()).Distinct().ToList();
            var mergedKind = kinds.Count == 1 ? kinds[0] : "merged";
            var label = mergedKind switch
            {
                "mc" => Loc["Merge.Mc"],
                "award" => Loc["Merge.Award"],
                "stage" => Loc["Merge.Stage"],
                "encore" => Loc["Merge.Encore"],
                _ => Loc["Merge.Generic"]
            };
            await EnqueueMergedAndStartAsync(rows, label, mergedKind);
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    private bool TryEnsureOutputDirectory(out string dir)
    {
        dir = string.IsNullOrWhiteSpace(OutputDirectory)
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyVideos), "AutoCut Exports")
            : OutputDirectory.Trim();
        if (OutputDirectory != dir)
            OutputDirectory = dir;
        try
        {
            Directory.CreateDirectory(dir);
            return true;
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
            return false;
        }
    }

    private string ResolveUniqueOutputPath(string dir, string fname)
    {
        var outPath = Path.Combine(dir, fname);
        if (!File.Exists(outPath) && !ExportQueue.Any(q => string.Equals(q.OutputPath, outPath, StringComparison.OrdinalIgnoreCase)))
            return outPath;

        var stem = Path.GetFileNameWithoutExtension(fname);
        var ext = Path.GetExtension(fname);
        var n = 2;
        while (File.Exists(Path.Combine(dir, $"{stem}-{n}{ext}")) ||
               ExportQueue.Any(q => string.Equals(q.OutputPath, Path.Combine(dir, $"{stem}-{n}{ext}"), StringComparison.OrdinalIgnoreCase)))
            n++;
        return Path.Combine(dir, $"{stem}-{n}{ext}");
    }

    private async Task EnqueueMergedAndStartAsync(List<SegmentRowViewModel> rows, string label, string kind)
    {
        if (ActiveSource is null || rows.Count == 0) return;
        SyncAudioTracksToSource();
        if (!TryEnsureOutputDirectory(out var outDir)) return;
        foreach (var row in rows)
            row.SyncBackToModel();

        var first = rows[0].Model;
        var stub = new SegmentItem
        {
            Id = $"merged-{kind}",
            Kind = kind,
            Title = label,
            FilenameLabel = label,
            Event = first.Event,
            StartFrame = rows[0].StartFrame,
            EndFrame = rows[^1].EndFrame,
            StartSeconds = rows[0].StartSeconds,
            EndSeconds = rows[^1].EndSeconds
        };
        var (fname, _) = NamingEngine.Render(
            ActiveSource, stub, SelectedVideoCodec, SelectedAudioCodec,
            FilenameTemplate, BroadcastDate, ReleaseTag, EventName, OutputContainer);
        var outPath = ResolveUniqueOutputPath(outDir, fname);

        ExportQueue.Add(new ExportQueueItem
        {
            SourceId = ActiveSource.Id,
            SourcePath = ActiveSource.FilePath,
            SourceFingerprint = ActiveSource.SourceFingerprint,
            WorkspaceDir = ActiveSource.WorkspaceDir,
            ClipId = stub.Id,
            Kind = kind,
            Unit = "segment",
            IsMerged = true,
            MergedClipIds = rows.Select(r => r.Id).ToList(),
            MergeLabel = label,
            DisplayName = $"{label} ({rows.Count})",
            OutputPath = outPath,
            Codec = SelectedVideoCodec,
            AudioCodec = SelectedAudioCodec,
            Container = OutputContainer,
            AudioStreams = new List<int>(ActiveSource.SelectedAudioStreams),
            StartFrame = rows[0].StartFrame,
            EndFrame = rows[^1].EndFrame,
            GenerateCollage = AutoGenerateCollage,
            CollageGrid = CollageGrid,
            CollageTheme = CollageTheme,
            FilenameTemplate = string.IsNullOrWhiteSpace(FilenameTemplate) ? null : FilenameTemplate,
            ReleaseTag = string.IsNullOrWhiteSpace(ReleaseTag) ? null : ReleaseTag,
            DateOverride = string.IsNullOrWhiteSpace(BroadcastDate) ? null : BroadcastDate
        });

        Project.ExportQueue = ExportQueue.ToList();
        AutoSaveProjectSafe();
        IsExportQueueTab = true;
        CurrentStage = WorkspaceStage.OutputSetup;
        await StartExportQueueAsync();
    }

    [RelayCommand]
    private void ClearCompletedQueue()
    {
        for (var i = ExportQueue.Count - 1; i >= 0; i--)
        {
            if (ExportQueue[i].Status is ExportTaskStatus.Completed or ExportTaskStatus.Cancelled)
                ExportQueue.RemoveAt(i);
        }
        Project.ExportQueue = ExportQueue.ToList();
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void ClearAllQueue()
    {
        try { _queueService.CancelCurrentRun(); } catch { }
        ExportQueue.Clear();
        Project.ExportQueue = new List<ExportQueueItem>();
        RaiseQueueStatsChanged();
        AutoSaveProjectSafe();
        StatusBanner = Loc["Output.QueueCleared"];
    }

    [RelayCommand]
    private void RemoveQueueItem(ExportQueueItem? item)
    {
        if (item is null) return;
        ExportQueue.Remove(item);
        Project.ExportQueue = ExportQueue.ToList();
        AutoSaveProjectSafe();
    }

    private bool AddSelectedToQueue()
    {
        if (ActiveSource is null) return false;
        SyncAudioTracksToSource();
        var selected = AllSegments.Where(s => s.IsSelectedForExport).ToList();
        if (selected.Count == 0)
        {
            StatusBanner = Loc["Status.SelectSegmentFirst"];
            return false;
        }

        if (!TryEnsureOutputDirectory(out var outDir))
            return false;

        var isChapterMode = string.Equals(ExportUnit, "chapter", StringComparison.OrdinalIgnoreCase);
        var enqueued = 0;

        foreach (var row in selected)
        {
            row.SyncBackToModel();
            if (isChapterMode)
            {
                foreach (var ch in row.Model.Chapters)
                {
                    var chapterStub = new SegmentItem
                    {
                        Id = ch.Id,
                        Kind = ch.Kind,
                        Artist = ch.Artist ?? row.Model.Artist,
                        Title = string.IsNullOrWhiteSpace(ch.Title) ? row.Model.Title : ch.Title,
                        FilenameLabel = ch.FilenameLabel ?? row.Model.FilenameLabel,
                        Event = row.Model.Event,
                        Award = row.Model.Award,
                        Episode = row.Model.Episode,
                        StartFrame = ch.StartFrame,
                        EndFrame = ch.EndFrame,
                        StartSeconds = ch.StartSeconds,
                        EndSeconds = ch.EndSeconds
                    };
                    var (chFname, _) = NamingEngine.Render(
                        ActiveSource, chapterStub, SelectedVideoCodec, SelectedAudioCodec,
                        FilenameTemplate, BroadcastDate, ReleaseTag, EventName, OutputContainer);
                    var chOutPath = ResolveUniqueOutputPath(outDir, chFname);
                    ExportQueue.Add(new ExportQueueItem
                    {
                        SourceId = ActiveSource.Id,
                        SourcePath = ActiveSource.FilePath,
                        SourceFingerprint = ActiveSource.SourceFingerprint,
                        WorkspaceDir = ActiveSource.WorkspaceDir,
                        ClipId = ch.Id,
                        Kind = ch.Kind,
                        Unit = "chapter",
                        DisplayName = chapterStub.DisplayTitle,
                        OutputPath = chOutPath,
                        Codec = SelectedVideoCodec,
                        AudioCodec = SelectedAudioCodec,
                        Container = OutputContainer,
                        AudioStreams = new List<int>(ActiveSource.SelectedAudioStreams),
                        StartFrame = ch.StartFrame,
                        EndFrame = ch.EndFrame,
                        GenerateCollage = AutoGenerateCollage,
                        CollageGrid = CollageGrid,
                        CollageTheme = CollageTheme,
                        FilenameTemplate = string.IsNullOrWhiteSpace(FilenameTemplate) ? null : FilenameTemplate,
                        ReleaseTag = string.IsNullOrWhiteSpace(ReleaseTag) ? null : ReleaseTag,
                        DateOverride = string.IsNullOrWhiteSpace(BroadcastDate) ? null : BroadcastDate
                    });
                    enqueued++;
                }
            }
            else
            {
                var (fname, _) = NamingEngine.Render(
                    ActiveSource, row.Model, SelectedVideoCodec, SelectedAudioCodec,
                    FilenameTemplate, BroadcastDate, ReleaseTag, EventName, OutputContainer);
                var outPath = ResolveUniqueOutputPath(outDir, fname);
                ExportQueue.Add(new ExportQueueItem
                {
                    SourceId = ActiveSource.Id,
                    SourcePath = ActiveSource.FilePath,
                    SourceFingerprint = ActiveSource.SourceFingerprint,
                    WorkspaceDir = ActiveSource.WorkspaceDir,
                    ClipId = row.Id,
                    Kind = row.Kind,
                    Unit = "segment",
                    DisplayName = row.DisplayTitle,
                    OutputPath = outPath,
                    Codec = SelectedVideoCodec,
                    AudioCodec = SelectedAudioCodec,
                    Container = OutputContainer,
                    AudioStreams = new List<int>(ActiveSource.SelectedAudioStreams),
                    StartFrame = row.StartFrame,
                    EndFrame = row.EndFrame,
                    GenerateCollage = AutoGenerateCollage,
                    CollageGrid = CollageGrid,
                    CollageTheme = CollageTheme,
                    FilenameTemplate = string.IsNullOrWhiteSpace(FilenameTemplate) ? null : FilenameTemplate,
                    ReleaseTag = string.IsNullOrWhiteSpace(ReleaseTag) ? null : ReleaseTag,
                    DateOverride = string.IsNullOrWhiteSpace(BroadcastDate) ? null : BroadcastDate
                });
                enqueued++;
            }
        }

        if (enqueued == 0)
        {
            StatusBanner = Loc["Status.SelectSegmentFirst"];
            return false;
        }

        Project.ExportQueue = ExportQueue.ToList();
        return true;
    }

    [RelayCommand]
    private async Task StartExportQueueAsync()
    {
        try
        {
            await _queueService.RunPendingAsync(Project, ExportQueue.ToList(), AutoSaveProjectSafe);
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private void CancelExportQueue()
    {
        try
        {
            _queueService.CancelCurrentRun();
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private async Task RetryFailedJobsAsync()
    {
        try
        {
            var failed = ExportQueue
                .Where(j => j.Status is ExportTaskStatus.Failed or ExportTaskStatus.Cancelled or ExportTaskStatus.Interrupted)
                .ToList();
            if (failed.Count == 0) return;
            await _queueService.RetryFailedAsync(Project, failed, AutoSaveProjectSafe);
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private async Task RetrySingleQueueItemAsync(ExportQueueItem? item)
    {
        if (item is null) return;
        try
        {
            await _queueService.RetryItemAsync(Project, item, AutoSaveProjectSafe);
        }
        catch (OperationCanceledException)
        {
            StatusBanner = Loc["Status.Cancelled"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.AutoCutError"], ex);
        }
    }

    [RelayCommand]
    private async Task ExportMetadataSidecarAsync(string? format)
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        var fmt = string.IsNullOrWhiteSpace(format) ? "csv" : format.Trim().ToLowerInvariant();
        if (!TryEnsureOutputDirectory(out var outDir))
            return;

        IsBusy = true;
        try
        {
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            var ext = fmt switch
            {
                "edl" => "edl",
                "xml" or "chapters-xml" => "xml",
                _ => "csv"
            };
            var apiFmt = fmt == "xml" ? "chapters-xml" : fmt;
            var baseName = Path.GetFileNameWithoutExtension(ActiveSource.FilePath);
            var dest = Path.Combine(outDir, $"{baseName}.{ext}");
            using var doc = await _sidecar.ExportMetadataSidecarAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, dest, apiFmt);
            StatusBanner = Loc.F("Status.MetadataExported", Path.GetFileName(dest));
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.MetadataExportFailed"], ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    // --- Studio Tools: Internal Dataset Trainer ---
    [RelayCommand]
    private async Task ExportInternalTrainingDatasetAsync()
    {
        if (!Edition.EnableModelTrainingTools || ActiveSource is null || !HasLocalVideoFile)
            return;
        IsBusy = true;
        try
        {
            var targetDir = string.IsNullOrWhiteSpace(InternalDatasetOutputDir)
                ? Path.Combine(OutputDirectory, $"dataset-{DateTime.UtcNow:yyyyMMdd-HHmmss}")
                : InternalDatasetOutputDir;
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            using var res = await _sidecar.ExportTrainingDatasetAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, targetDir);
            var count = res.RootElement.GetProperty("samples").GetInt32();
            StatusBanner = Loc.F("Status.DatasetExported", count, targetDir);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.DatasetFailed"], ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    public void SaveProjectTo(string path)
    {
        SyncProjectSnapshot();
        _projectFilePath = path;
        ProjectStorage.Save(Project, path);
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Status.ProjectSaved", Path.GetFileName(path));
    }

    private void SyncProjectSnapshot()
    {
        SyncAudioTracksToSource();
        foreach (var row in AllSegments)
            row.SyncBackToModel();

        Project.EventName = EventName;
        Project.BroadcastDate = BroadcastDate;
        Project.ProgramPreset = string.IsNullOrWhiteSpace(SelectedProgramPreset) ? "auto" : SelectedProgramPreset;
        Project.OutputDirectory = OutputDirectory;
        Project.OutputContainer = OutputContainer;
        Project.FilenameTemplate = FilenameTemplate;
        Project.ReleaseTag = ReleaseTag;
        Project.VideoCodec = SelectedVideoCodec;
        Project.AudioCodec = SelectedAudioCodec;
        Project.ActiveSourceId = ActiveSource?.Id;
        Project.Collage = new CollageSettings
        {
            AutoGenerateAfterExport = AutoGenerateCollage,
            Grid = CollageGrid,
            Theme = CollageTheme,
            TileWidth = CollageTileWidth
        };
        Project.ExportQueue = ExportQueue.ToList();
    }

    [RelayCommand]
    private void RestoreAutoSavedSession()
    {
        if (!ProjectStorage.HasAutoSaveSession) return;
        try
        {
            OpenProjectFrom(ProjectStorage.DefaultAutoSavePath);
            _projectFilePath = null;
            if (ActiveSource is not null)
                CurrentStage = WorkspaceStage.Cut;
        }
        catch (Exception ex)
        {
            RecordError(Loc["Status.ImportFailed"], ex);
        }
    }

    public void TryRestoreAutoSaveOnStartup()
    {
        if (SuppressAutoSave || Sources.Count > 0 || !ProjectStorage.HasAutoSaveSession)
            return;
        try
        {
            var doc = ProjectStorage.Load(ProjectStorage.DefaultAutoSavePath);
            if (doc.Sources.Count == 0 && doc.ExportQueue.Count == 0)
                return;
            OpenProjectFrom(ProjectStorage.DefaultAutoSavePath);
            _projectFilePath = null;
            AutoSaveStatusText = Loc.F("Status.AutoSavedAt", doc.UpdatedAtUtc.ToLocalTime().ToString("HH:mm"));
        }
        catch { }
    }

    public void OpenProjectFrom(string path)
    {
        var loaded = ProjectStorage.Load(path);
        _projectFilePath = path;
        Project = loaded;
        EventName = loaded.EventName;
        BroadcastDate = loaded.BroadcastDate;
        if (!string.IsNullOrWhiteSpace(loaded.ProgramPreset))
            SelectedProgramPreset = NormalizeProgramPreset(loaded.ProgramPreset);
        OutputDirectory = loaded.OutputDirectory;
        OutputContainer = string.IsNullOrWhiteSpace(loaded.OutputContainer) ? "auto" : loaded.OutputContainer;
        FilenameTemplate = loaded.FilenameTemplate;
        ReleaseTag = loaded.ReleaseTag;
        SelectedVideoCodec = NormalizeVideoCodec(loaded.VideoCodec);
        SelectedAudioCodec = loaded.AudioCodec;
        AutoGenerateCollage = loaded.Collage.AutoGenerateAfterExport;
        CollageGrid = loaded.Collage.Grid;
        CollageTheme = loaded.Collage.Theme;
        CollageTileWidth = loaded.Collage.TileWidth;

        Sources.Clear();
        foreach (var s in loaded.Sources)
            Sources.Add(s);
        ExportQueue.Clear();
        foreach (var q in loaded.ExportQueue)
        {
            if (q.Status is ExportTaskStatus.Running or ExportTaskStatus.Queued)
                q.Status = ExportTaskStatus.Interrupted;
            ExportQueue.Add(q);
        }

        ActiveSource = Sources.FirstOrDefault(s => s.Id == loaded.ActiveSourceId) ?? Sources.FirstOrDefault();
        if (ActiveSource is not null)
            CurrentStage = WorkspaceStage.Cut;
        OnPropertyChanged(nameof(HasSources));
        StatusBanner = Loc.F("Status.ProjectOpened", Path.GetFileName(path));
    }

    private async Task LoadAnalysisPreviewAsync(string path)
    {
        try
        {
            var bmp = await Task.Run(() => new Bitmap(path));
            await Dispatcher.UIThread.InvokeAsync(() =>
            {
                if (IsAnalyzing)
                    AnalysisPreviewBitmap = bmp;
            });
        }
        catch { }
    }

    public void SelectSegmentById(string id, bool jumpToStart = true)
    {
        var found = AllSegments.FirstOrDefault(s => s.Id == id);
        if (found is null) return;
        if (!jumpToStart)
        {
            _suppressJumpOnSegmentSelect = true;
            try
            {
                SelectedSegment = found;
            }
            finally
            {
                _suppressJumpOnSegmentSelect = false;
            }
        }
        else
        {
            SelectedSegment = found;
        }
    }

    private void RecordError(string prefix, Exception ex)
    {
        StatusBanner = $"{prefix}: {ex.Message}";
        LastErrorDetails = ex is SidecarException se
            ? $"{prefix} (exit {se.ExitCode}):\n{se.Message}\n\n--- Sidecar Log ---\n{se.FullDetails}"
            : $"{prefix}:\n{ex}";
    }

    private void RaiseQueueStatsChanged()
    {
        OnPropertyChanged(nameof(CompletedQueueText));
        OnPropertyChanged(nameof(PendingQueueText));
        OnPropertyChanged(nameof(FailedQueueText));
        OnPropertyChanged(nameof(CollageQueueText));
        OnPropertyChanged(nameof(HasQueueItems));
        OnPropertyChanged(nameof(ShowDockedQueueStrip));
        OnPropertyChanged(nameof(IsQueueRunning));
        OnPropertyChanged(nameof(HasPendingQueueJobs));
        OnPropertyChanged(nameof(HasFailedQueueJobs));
        OnPropertyChanged(nameof(HasQueuedOrRunningJobs));
        OnPropertyChanged(nameof(QueueTabLabel));
    }

    private void ApplyTimelineEdit(
        Func<IReadOnlyList<SegmentItem>, List<SegmentItem>> mutator,
        string? keepSelectedId = null,
        string? autoSelectKeptId = null)
    {
        if (ActiveSource is null) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        ActiveSource.Segments = mutator(ActiveSource.Segments);
        _suppressJumpOnSegmentSelect = true;
        try
        {
            RebuildSegmentViewModels();
            if (!string.IsNullOrEmpty(autoSelectKeptId))
            {
                var promoted = AllSegments.FirstOrDefault(s => s.Id == autoSelectKeptId);
                if (promoted is not null)
                    promoted.IsSelectedForExport = true;
            }
            if (!string.IsNullOrEmpty(keepSelectedId))
            {
                var target = AllSegments.FirstOrDefault(s => s.Id == keepSelectedId);
                if (target is not null)
                    SelectedSegment = target;
            }
        }
        finally
        {
            _suppressJumpOnSegmentSelect = false;
        }
        SyncSelectionCounts();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(CanMergeWithPrevious));
        OnPropertyChanged(nameof(CanMergeWithNext));
        OnPropertyChanged(nameof(IsSelectedKept));
        OnPropertyChanged(nameof(SelectedSegmentTitleSummary));
        OnPropertyChanged(nameof(TimelineSegments));
        OnPropertyChanged(nameof(SelectedSegmentInTimecode));
        OnPropertyChanged(nameof(SelectedSegmentOutTimecode));
        OnPropertyChanged(nameof(SelectedSegmentDurationText));
        OnPropertyChanged(nameof(SelectedStartSeconds));
        OnPropertyChanged(nameof(SelectedEndSeconds));
        RefreshSelectedEvidenceBadges();
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
    }

    // =========================================================================
    // Phase 4: Real Keyframe Index, X-Ray Inspector, Face Studio & Setlist Sync
    // =========================================================================

    partial void OnHasFaceModelsChanged(bool value) => OnPropertyChanged(nameof(NeedsFaceModelsDownload));
    partial void OnIsFaceBatchTabChanged(bool value) => OnPropertyChanged(nameof(IsFaceSingleTab));
    partial void OnNewFacePersonNameChanged(string value) => OnPropertyChanged(nameof(FaceTargetLabel));

    partial void OnSelectedFacePersonChanged(FacePersonRowViewModel? value)
    {
        foreach (var row in FacePeople)
            row.IsSelected = ReferenceEquals(row, value);
        OnPropertyChanged(nameof(FaceTargetLabel));
    }

    private async Task LoadKeyframesFromIndexAsync(EventSource src)
    {
        if (string.IsNullOrWhiteSpace(src.WorkspaceDir))
            return;
        var indexPath = Path.Combine(src.WorkspaceDir, "index.json");
        if (!File.Exists(indexPath))
            return;
        try
        {
            var jsonText = await File.ReadAllTextAsync(indexPath);
            var secondsList = await Task.Run(() =>
            {
                using var doc = JsonDocument.Parse(jsonText);
                if (!doc.RootElement.TryGetProperty("index", out var idxEl) || idxEl.ValueKind != JsonValueKind.Object)
                    return Array.Empty<double>();
                if (!idxEl.TryGetProperty("keyframes", out var kfArr) || kfArr.ValueKind != JsonValueKind.Array)
                    return Array.Empty<double>();

                var pts = new List<long>();
                if (idxEl.TryGetProperty("pts", out var ptsArr) && ptsArr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var p in ptsArr.EnumerateArray())
                    {
                        if (p.TryGetInt64(out var val))
                            pts.Add(val);
                    }
                }

                double tbSec = 0.0;
                if (idxEl.TryGetProperty("video", out var vidEl)
                    && vidEl.TryGetProperty("time_base", out var tbEl)
                    && tbEl.ValueKind == JsonValueKind.String)
                {
                    var parts = (tbEl.GetString() ?? "").Split('/');
                    if (parts.Length == 2
                        && double.TryParse(parts[0], NumberStyles.Any, CultureInfo.InvariantCulture, out var num)
                        && double.TryParse(parts[1], NumberStyles.Any, CultureInfo.InvariantCulture, out var den)
                        && den > 0)
                    {
                        tbSec = num / den;
                    }
                }

                var firstPts = pts.Count > 0 ? pts[0] : 0L;
                var result = new List<double>(kfArr.GetArrayLength());
                foreach (var kfEl in kfArr.EnumerateArray())
                {
                    if (!kfEl.TryGetInt32(out var kf))
                        continue;
                    double sec;
                    if (tbSec > 0 && kf >= 0 && kf < pts.Count)
                        sec = Math.Max(0.0, (pts[kf] - firstPts) * tbSec);
                    else
                        sec = TimelineOperations.FrameToSeconds(kf, src.FrameCount, src.DurationSeconds);
                    result.Add(sec);
                }
                return result.ToArray();
            });

            if (ReferenceEquals(ActiveSource, src))
                KeyframeSeconds = secondsList;
        }
        catch { /* Non-fatal keyframe tick load */ }
    }

    private void RefreshSelectedEvidenceBadges()
    {
        SelectedEvidenceBadges.Clear();
        if (SelectedSegment is null)
            return;
        SelectedEvidenceBadges.Add($"{SelectedSegment.Kind.ToUpperInvariant()} · {SelectedSegment.Id}");
        SelectedEvidenceBadges.Add($"{SelectedSegment.StartSeconds:F2}s → {SelectedSegment.EndSeconds:F2}s ({SelectedSegment.EndFrame - SelectedSegment.StartFrame}f)");
        if (!string.IsNullOrWhiteSpace(SelectedSegment.StartNote))
            SelectedEvidenceBadges.Add($"IN: {SelectedSegment.StartNote}");
        if (!string.IsNullOrWhiteSpace(SelectedSegment.EndNote))
            SelectedEvidenceBadges.Add($"OUT: {SelectedSegment.EndNote}");

        if (SelectedSegment.Roles.Count > 0)
        {
            var roleNames = string.Join(", ", SelectedSegment.Roles.Take(4).Select(r => r.Name));
            SelectedEvidenceBadges.Add($"FACE: {roleNames}");
        }

        if (XRaySamples is { Count: > 0 } samples)
        {
            var s0 = SelectedSegment.StartSeconds;
            var s1 = SelectedSegment.EndSeconds;
            var inSpan = samples.Where(p => p.TimeSeconds >= s0 && p.TimeSeconds <= s1).ToList();
            if (inSpan.Count > 0)
            {
                var avgMusic = inSpan.Average(p => p.Music);
                var avgSpeech = inSpan.Average(p => p.Speech);
                var maxFaces = inSpan.Max(p => p.FaceCount);
                SelectedEvidenceBadges.Add($"AUDIO: ♪{avgMusic:P0} / 🗣{avgSpeech:P0}");
                if (maxFaces > 0)
                    SelectedEvidenceBadges.Add($"FACES: max {maxFaces}");
                var ocrs = inSpan
                    .Select(p => p.Ocr)
                    .Where(o => !string.IsNullOrWhiteSpace(o))
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .Take(2)
                    .ToList();
                foreach (var ocrText in ocrs)
                    SelectedEvidenceBadges.Add($"OCR: {ocrText}");
            }
        }
    }

    [RelayCommand]
    private async Task LoadXRayAsync()
    {
        RefreshSelectedEvidenceBadges();
        if (ActiveSource is null)
        {
            XRaySamples = Array.Empty<XRaySamplePoint>();
            XRayDurationSeconds = 1.0;
            XRaySummaryText = Loc["XRay.NoData"];
            return;
        }
        XRayDurationSeconds = Math.Max(0.1, ActiveSource.DurationSeconds);
        var xrayPath = string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir)
            ? ""
            : Path.Combine(ActiveSource.WorkspaceDir, "xray.json");
        if (string.IsNullOrWhiteSpace(xrayPath) || !File.Exists(xrayPath))
        {
            XRaySamples = Array.Empty<XRaySamplePoint>();
            XRaySummaryText = Loc["XRay.NoData"];
            return;
        }
        try
        {
            var jsonText = await File.ReadAllTextAsync(xrayPath);
            var parsed = await Task.Run(() =>
            {
                using var doc = JsonDocument.Parse(jsonText);
                var root = doc.RootElement;
                var dur = root.TryGetProperty("duration_seconds", out var dEl) ? dEl.GetDouble() : XRayDurationSeconds;
                var list = new List<XRaySamplePoint>();
                if (root.TryGetProperty("samples", out var sArr) && sArr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var s in sArr.EnumerateArray())
                    {
                        var t = s.TryGetProperty("t", out var tEl) ? tEl.GetDouble() : 0.0;
                        var m = s.TryGetProperty("music", out var mEl) ? mEl.GetDouble() : 0.0;
                        var sp = s.TryGetProperty("speech", out var spEl) ? spEl.GetDouble() : 0.0;
                        var sg = s.TryGetProperty("singing", out var sgEl) ? sgEl.GetDouble() : 0.0;
                        var sc = s.TryGetProperty("scene", out var scEl) && scEl.ValueKind == JsonValueKind.String ? scEl.GetString() : null;
                        double? wm = s.TryGetProperty("watermark", out var wmEl) && wmEl.ValueKind == JsonValueKind.Number ? wmEl.GetDouble() : null;
                        var fc = s.TryGetProperty("face_count", out var fcEl) && fcEl.ValueKind == JsonValueKind.Number ? fcEl.GetInt32() : 0;
                        var ocr = s.TryGetProperty("ocr", out var oEl) && oEl.ValueKind == JsonValueKind.String ? oEl.GetString() : null;
                        list.Add(new XRaySamplePoint(t, m, sp, sg, sc, wm, fc, ocr));
                    }
                }
                return (dur, list);
            });
            XRayDurationSeconds = Math.Max(0.1, parsed.dur);
            XRaySamples = parsed.list;
            XRaySummaryText = Loc.F("XRay.LoadedSummary", parsed.list.Count, ActiveSource.Segments.Count);
            RefreshSelectedEvidenceBadges();
        }
        catch (Exception ex)
        {
            XRaySamples = Array.Empty<XRaySamplePoint>();
            XRaySummaryText = ex.Message;
        }
    }

    public void NudgeSelectedStartFrames(int deltaFrames)
    {
        if (ActiveSource is null || SelectedSegment is null || deltaFrames == 0) return;
        var targetId = SelectedSegment.Id;
        var target = Math.Clamp(SelectedSegment.StartFrame + deltaFrames, 0, Math.Max(0, SelectedSegment.EndFrame - 1));
        ApplyTimelineEdit(segs => TimelineOperations.SetSegmentInPoint(segs, targetId, target, ActiveSource.FrameCount, ActiveSource.DurationSeconds), keepSelectedId: targetId);
        JumpToFrame(target);
    }

    public void NudgeSelectedEndFrames(int deltaFrames)
    {
        if (ActiveSource is null || SelectedSegment is null || deltaFrames == 0) return;
        var targetId = SelectedSegment.Id;
        var target = Math.Clamp(SelectedSegment.EndFrame + deltaFrames, Math.Min(ActiveSource.FrameCount, SelectedSegment.StartFrame + 1), ActiveSource.FrameCount);
        ApplyTimelineEdit(segs => TimelineOperations.SetSegmentOutPoint(segs, targetId, target, ActiveSource.FrameCount, ActiveSource.DurationSeconds), keepSelectedId: targetId);
        JumpToFrame(Math.Max(0, target - 1));
    }

    private static Bitmap? DecodeBase64Bitmap(string? base64)
    {
        if (string.IsNullOrWhiteSpace(base64))
            return null;
        try
        {
            var bytes = Convert.FromBase64String(base64);
            using var ms = new MemoryStream(bytes);
            return new Bitmap(ms);
        }
        catch
        {
            return null;
        }
    }

    public string? ResolveFaceModelsDir()
    {
        var candidates = new List<string>();
        var env = Environment.GetEnvironmentVariable("AUTOCUT_FACE_MODELS");
        if (!string.IsNullOrWhiteSpace(env))
            candidates.Add(env);
        if (!string.IsNullOrWhiteSpace(ActiveSource?.WorkspaceDir))
        {
            candidates.Add(Path.Combine(ActiveSource.WorkspaceDir, "face-models"));
            var parent = Path.GetDirectoryName(ActiveSource.WorkspaceDir);
            if (!string.IsNullOrWhiteSpace(parent))
                candidates.Add(Path.Combine(parent, "face-models"));
        }
        var repoRoot = _sidecar.Options.RepositoryRoot;
        if (!string.IsNullOrWhiteSpace(repoRoot))
        {
            candidates.Add(Path.Combine(repoRoot, ".autocut-work", "face-models"));
            candidates.Add(Path.Combine(repoRoot, "programs", "face-models"));
        }
        var macResources = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "Resources"));
        candidates.Add(Path.Combine(macResources, "programs", "face-models"));
        candidates.Add(Path.Combine(macResources, ".autocut-work", "face-models"));
        candidates.Add(Path.Combine(AppContext.BaseDirectory, "programs", "face-models"));
        var cur = Directory.GetCurrentDirectory();
        candidates.Add(Path.Combine(cur, ".autocut-work", "face-models"));
        candidates.Add(Path.Combine(cur, "programs", "face-models"));
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(home))
            candidates.Add(Path.Combine(home, ".cache", "autocut", "face-models"));

        foreach (var dir in candidates)
        {
            if (Directory.Exists(dir)
                && File.Exists(Path.Combine(dir, "face_detection_yunet_2023mar.onnx"))
                && File.Exists(Path.Combine(dir, "face_recognition_sface_2021dec.onnx")))
            {
                return dir;
            }
        }
        return null;
    }

    private static string DefaultFaceLibraryDbPath =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AutoCutStudio", "faces.db");

    [RelayCommand]
    private void SetFaceResultsTab(string? tab)
    {
        IsFaceBatchTab = string.Equals(tab, "batch", StringComparison.OrdinalIgnoreCase);
    }

    public void SelectFacePerson(FacePersonRowViewModel? person)
    {
        SelectedFacePerson = ReferenceEquals(SelectedFacePerson, person) ? null : person;
    }

    [RelayCommand]
    private async Task DownloadFaceModelsAsync()
    {
        if (IsFaceBusy) return;
        IsFaceBusy = true;
        FaceModelsStatusText = Loc["Face.DownloadingModels"];
        StatusBanner = FaceModelsStatusText;
        try
        {
            using var doc = await _sidecar.RunFaceCliAsync(["download-models"]);
            await RefreshFaceLibraryAsync();
            StatusBanner = Loc["Face.ModelsDownloadedBanner"];
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
            FaceModelsStatusText = Loc["Face.ModelsMissing"];
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    [RelayCommand]
    private async Task RefreshFaceLibraryAsync()
    {
        var modelsDir = ResolveFaceModelsDir();
        HasFaceModels = modelsDir is not null;
        if (modelsDir is null)
        {
            FaceModelsStatusText = Loc["Face.ModelsMissing"];
            FacePeople.Clear();
            SelectedFacePerson = null;
            OnPropertyChanged(nameof(HasFacePeople));
            return;
        }
        FaceModelsStatusText = Loc["Face.ModelsReady"];
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        IsFaceBusy = true;
        try
        {
            var prevId = SelectedFacePerson?.PersonId;
            using var doc = await _sidecar.RunFaceCliAsync(["--library", DefaultFaceLibraryDbPath, "--models", modelsDir, "list"]);
            var rows = await ParseFaceCatalogRowsAsync(doc.RootElement);
            FacePeople.Clear();
            foreach (var r in rows)
                FacePeople.Add(r);
            OnPropertyChanged(nameof(HasFacePeople));
            SelectedFacePerson = !string.IsNullOrWhiteSpace(prevId)
                ? FacePeople.FirstOrDefault(p => p.PersonId == prevId) ?? FacePeople.FirstOrDefault()
                : FacePeople.FirstOrDefault();
        }
        catch (Exception ex)
        {
            FaceModelsStatusText = ex.Message;
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    private static Task<List<FacePersonRowViewModel>> ParseFaceCatalogRowsAsync(JsonElement root)
    {
        var rawPeople = new List<FacePerson>();
        var sampleCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        if (root.TryGetProperty("samples", out var sArr) && sArr.ValueKind == JsonValueKind.Array)
        {
            foreach (var s in sArr.EnumerateArray())
            {
                var pid = s.TryGetProperty("person_id", out var pidEl) ? pidEl.GetString() ?? "" : "";
                if (!string.IsNullOrWhiteSpace(pid))
                    sampleCounts[pid] = sampleCounts.GetValueOrDefault(pid) + 1;
            }
        }
        if (root.TryGetProperty("people", out var pArr) && pArr.ValueKind == JsonValueKind.Array)
        {
            foreach (var p in pArr.EnumerateArray())
            {
                var id = p.TryGetProperty("id", out var idEl) ? idEl.GetString() ?? "" : "";
                var group = p.TryGetProperty("group", out var gEl) && gEl.ValueKind == JsonValueKind.String ? gEl.GetString() ?? "" : "";
                var thumb = p.TryGetProperty("thumbnail_b64", out var tEl) && tEl.ValueKind == JsonValueKind.String ? tEl.GetString() : null;
                var sc = p.TryGetProperty("sample_count", out var scEl) && scEl.ValueKind == JsonValueKind.Number
                    ? scEl.GetInt32()
                    : sampleCounts.GetValueOrDefault(id);
                var aliases = new List<string>();
                if (p.TryGetProperty("names", out var nArr) && nArr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var n in nArr.EnumerateArray())
                    {
                        var val = n.GetString();
                        if (!string.IsNullOrWhiteSpace(val)) aliases.Add(val);
                    }
                }
                rawPeople.Add(new FacePerson
                {
                    PersonId = id,
                    DisplayName = aliases.FirstOrDefault() ?? id,
                    GroupName = group,
                    Aliases = aliases,
                    SampleCount = sc,
                    ThumbnailBase64 = thumb,
                });
            }
        }

        return Task.Run(() => rawPeople
            .Select(model => new FacePersonRowViewModel(model, DecodeBase64Bitmap(model.ThumbnailBase64)))
            .ToList());
    }

    private static string BuildFacePersonId(string name)
    {
        var pid = string.Concat(name.ToLowerInvariant().Where(c => (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')).Trim('-');
        return string.IsNullOrWhiteSpace(pid)
            ? $"idol-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}"
            : pid;
    }

    [RelayCommand]
    private async Task AddFacePersonAsync()
    {
        var name = NewFacePersonName.Trim();
        if (string.IsNullOrWhiteSpace(name)) return;
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        var pid = BuildFacePersonId(name);
        if (FacePeople.Any(p => p.PersonId == pid))
            pid = $"{pid}-{DateTimeOffset.UtcNow.ToUnixTimeSeconds() % 10000}";
        IsFaceBusy = true;
        try
        {
            var args = new List<string> { "--library", DefaultFaceLibraryDbPath, "--models", modelsDir, "add-person", pid, name };
            if (!string.IsNullOrWhiteSpace(NewFacePersonGroup))
            {
                args.Add("--group");
                args.Add(NewFacePersonGroup.Trim());
            }
            using var _ = await _sidecar.RunFaceCliAsync(args);
            NewFacePersonName = "";
            await RefreshFaceLibraryAsync();
            var added = FacePeople.FirstOrDefault(p => p.PersonId == pid);
            if (added is not null)
                SelectedFacePerson = added;
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    public async Task RemoveFacePersonAsync(FacePersonRowViewModel? person)
    {
        if (person is null) return;
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) return;
        IsFaceBusy = true;
        try
        {
            using var _ = await _sidecar.RunFaceCliAsync(["--library", DefaultFaceLibraryDbPath, "--models", modelsDir, "remove", "person", person.PersonId]);
            await RefreshFaceLibraryAsync();
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    [RelayCommand]
    private async Task DetectCurrentFrameFacesAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        IsFaceBusy = true;
        DetectedFrameFaces.Clear();
        OnPropertyChanged(nameof(HasDetectedFrameFaces));
        try
        {
            var args = new List<string>
            {
                "--models", modelsDir,
                "detect-frame", ActiveSource.FilePath,
                "--work", ActiveSource.WorkspaceDir,
                "--frame", CurrentFrame.ToString(CultureInfo.InvariantCulture)
            };
            if (ActiveSource.VideoStreamIndex >= 0)
            {
                args.Add("--video-stream");
                args.Add(ActiveSource.VideoStreamIndex.ToString(CultureInfo.InvariantCulture));
            }
            using var doc = await _sidecar.RunFaceCliAsync(args);
            var rawFaces = new List<(int Num, double Conf, string? Thumb)>();
            if (doc.RootElement.TryGetProperty("faces", out var fArr) && fArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var f in fArr.EnumerateArray())
                {
                    var num = f.TryGetProperty("face_number", out var nEl) ? nEl.GetInt32() : rawFaces.Count + 1;
                    var conf = f.TryGetProperty("confidence", out var cEl) ? cEl.GetDouble() : 0.0;
                    var tb = f.TryGetProperty("thumbnail_b64", out var tEl) && tEl.ValueKind == JsonValueKind.String ? tEl.GetString() : null;
                    rawFaces.Add((num, conf, tb));
                }
            }
            var tiles = await Task.Run(() => rawFaces
                .Select(x => new DetectedFaceTileViewModel
                {
                    FaceNumber = x.Num,
                    Confidence = x.Conf,
                    Thumbnail = DecodeBase64Bitmap(x.Thumb)
                })
                .ToList());
            foreach (var tile in tiles)
                DetectedFrameFaces.Add(tile);
            OnPropertyChanged(nameof(HasDetectedFrameFaces));
            FaceDetectionHintText = tiles.Count > 0
                ? Loc.F("Face.DetectedCountHint", tiles.Count, CurrentFrame)
                : Loc["Face.NoFacesInFrame"];
            StatusBanner = FaceDetectionHintText;
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    public async Task EnrollDetectedFaceAsync(DetectedFaceTileViewModel? tile)
    {
        if (tile is null) return;
        var target = SelectedFacePerson;
        if (target is null && !string.IsNullOrWhiteSpace(NewFacePersonName))
        {
            await AddFacePersonAsync();
            target = SelectedFacePerson;
        }
        if (target is null)
        {
            StatusBanner = Loc["Face.TargetPickHint"];
            return;
        }
        await EnrollPersonFromCurrentFrameAsync(target, faceNumber: tile.FaceNumber);
    }

    public async Task EnrollPersonFromCurrentFrameAsync(FacePersonRowViewModel? person, int? faceNumber = null)
    {
        if (person is null || ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        var sampleId = $"f{CurrentFrame}-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}";
        IsFaceBusy = true;
        try
        {
            var args = new List<string>
            {
                "--library", DefaultFaceLibraryDbPath, "--models", modelsDir,
                "enroll-frame", ActiveSource.FilePath, person.PersonId, sampleId,
                "--work", ActiveSource.WorkspaceDir, "--frame", CurrentFrame.ToString(CultureInfo.InvariantCulture)
            };
            if (faceNumber.HasValue)
            {
                args.Add("--face");
                args.Add(faceNumber.Value.ToString(CultureInfo.InvariantCulture));
            }
            else
            {
                args.Add("--auto-largest");
            }
            if (ActiveSource.VideoStreamIndex >= 0)
            {
                args.Add("--video-stream");
                args.Add(ActiveSource.VideoStreamIndex.ToString(CultureInfo.InvariantCulture));
            }
            using var _ = await _sidecar.RunFaceCliAsync(args);
            await RefreshFaceLibraryAsync();
            StatusBanner = Loc.F("Face.EnrolledBanner", person.DisplayName, CurrentFrame);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    public async Task EnrollPersonFromImageFileAsync(FacePersonRowViewModel? person, string imagePath)
    {
        if (person is null || string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath))
            return;
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        var sampleId = $"img-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}";
        IsFaceBusy = true;
        try
        {
            using var _ = await _sidecar.RunFaceCliAsync([
                "--library", DefaultFaceLibraryDbPath, "--models", modelsDir,
                "enroll-image", imagePath, person.PersonId, sampleId, "--auto-largest"
            ]);
            await RefreshFaceLibraryAsync();
            StatusBanner = Loc.F("Face.EnrolledImageBanner", person.DisplayName, Path.GetFileName(imagePath));
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    public async Task EnrollPersonFromSelectedStageAsync(FacePersonRowViewModel? person)
    {
        if (person is null || ActiveSource is null || SelectedSegment is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        IsFaceBusy = true;
        try
        {
            var args = new List<string>
            {
                "--library", DefaultFaceLibraryDbPath, "--models", modelsDir,
                "enroll-stage", ActiveSource.FilePath, person.PersonId,
                "--work", ActiveSource.WorkspaceDir,
                "--start-frame", SelectedSegment.StartFrame.ToString(CultureInfo.InvariantCulture),
                "--end-frame", SelectedSegment.EndFrame.ToString(CultureInfo.InvariantCulture),
                "--max-samples", "6"
            };
            if (ActiveSource.VideoStreamIndex >= 0)
            {
                args.Add("--video-stream");
                args.Add(ActiveSource.VideoStreamIndex.ToString(CultureInfo.InvariantCulture));
            }
            using var doc = await _sidecar.RunFaceCliAsync(args);
            var added = doc.RootElement.TryGetProperty("enrolled_count", out var eEl)
                ? eEl.GetInt32()
                : (doc.RootElement.TryGetProperty("added_count", out var aEl) ? aEl.GetInt32() : 0);
            await RefreshFaceLibraryAsync();
            StatusBanner = Loc.F("Face.EnrolledStageBanner", person.DisplayName, added);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    [RelayCommand]
    private async Task ScanSelectedSegmentFacesAsync()
    {
        if (ActiveSource is null || SelectedSegment is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        IsFaceBatchTab = false;
        IsFaceBusy = true;
        FaceScanMatches.Clear();
        try
        {
            var args = new List<string>
            {
                "--library", DefaultFaceLibraryDbPath, "--models", modelsDir,
                "scan", ActiveSource.FilePath, "--work", ActiveSource.WorkspaceDir,
                "--start-frame", SelectedSegment.StartFrame.ToString(CultureInfo.InvariantCulture),
                "--end-frame", SelectedSegment.EndFrame.ToString(CultureInfo.InvariantCulture),
                "--samples", "8"
            };
            if (ActiveSource.VideoStreamIndex >= 0)
            {
                args.Add("--video-stream");
                args.Add(ActiveSource.VideoStreamIndex.ToString(CultureInfo.InvariantCulture));
            }
            using var doc = await _sidecar.RunFaceCliAsync(args);
            if (doc.RootElement.TryGetProperty("candidates", out var cArr) && cArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var c in cArr.EnumerateArray())
                {
                    var pid = c.TryGetProperty("person_id", out var pEl) ? pEl.GetString() ?? "" : "";
                    var grp = c.TryGetProperty("group", out var gEl) && gEl.ValueKind == JsonValueKind.String ? gEl.GetString() ?? "" : "";
                    var score = c.TryGetProperty("best_score", out var sEl) ? sEl.GetDouble() : 0.0;
                    var hits = c.TryGetProperty("matched_frames", out var hEl) ? hEl.GetInt32() : 0;
                    var firstFrame = SelectedSegment.StartFrame;
                    if (c.TryGetProperty("evidence", out var evArr) && evArr.ValueKind == JsonValueKind.Array && evArr.GetArrayLength() > 0)
                    {
                        var firstEv = evArr[0];
                        if (firstEv.TryGetProperty("frame", out var fEl)) firstFrame = fEl.GetInt32();
                    }
                    var dispName = pid;
                    if (c.TryGetProperty("names", out var nArr) && nArr.ValueKind == JsonValueKind.Array && nArr.GetArrayLength() > 0)
                        dispName = nArr[0].GetString() ?? pid;
                    FaceScanMatches.Add(new FaceScanMatch
                    {
                        PersonId = pid,
                        DisplayName = dispName,
                        GroupName = grp,
                        Score = score,
                        MatchedFrames = hits,
                        Frame = firstFrame,
                        Confirmed = score >= 0.36,
                    });
                }
            }
            StatusBanner = Loc.F("Face.ScanDoneBanner", FaceScanMatches.Count);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    [RelayCommand]
    private async Task ScanAllSegmentsFacesAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        var modelsDir = ResolveFaceModelsDir();
        if (modelsDir is null) { FaceModelsStatusText = Loc["Face.ModelsMissing"]; return; }
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultFaceLibraryDbPath)!);
        IsFaceBatchTab = true;
        IsFaceBusy = true;
        BatchFaceScanItems.Clear();
        OnPropertyChanged(nameof(HasBatchFaceScanItems));
        try
        {
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            var args = new List<string>
            {
                "--library", DefaultFaceLibraryDbPath, "--models", modelsDir,
                "scan-all", ActiveSource.FilePath, "--work", ActiveSource.WorkspaceDir,
                "--manifest", reviewedPath, "--samples", "6"
            };
            if (ActiveSource.VideoStreamIndex >= 0)
            {
                args.Add("--video-stream");
                args.Add(ActiveSource.VideoStreamIndex.ToString(CultureInfo.InvariantCulture));
            }
            using var doc = await _sidecar.RunFaceCliAsync(args);
            var segTitleMap = ActiveSource.Segments.ToDictionary(s => s.Id, s => s.DisplayTitle, StringComparer.Ordinal);
            if (doc.RootElement.TryGetProperty("results", out var rArr) && rArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var r in rArr.EnumerateArray())
                {
                    var segId = r.TryGetProperty("segment_id", out var sidEl) ? sidEl.GetString() ?? "" : "";
                    BatchFaceScanItems.Add(new BatchFaceScanItem
                    {
                        SegmentId = segId,
                        SegmentTitle = segTitleMap.GetValueOrDefault(segId, segId),
                        Kind = r.TryGetProperty("kind", out var kEl) ? kEl.GetString() ?? "stage" : "stage",
                        SuggestedArtist = r.TryGetProperty("suggested_artist", out var saEl) ? saEl.GetString() ?? "" : "",
                        PersonName = r.TryGetProperty("person_name", out var pnEl) ? pnEl.GetString() ?? "" : "",
                        GroupName = r.TryGetProperty("group", out var gEl) && gEl.ValueKind == JsonValueKind.String ? gEl.GetString() ?? "" : "",
                        Score = r.TryGetProperty("best_score", out var sEl) ? sEl.GetDouble() : 0.0,
                        MatchedFrames = r.TryGetProperty("matched_frames", out var hEl) ? hEl.GetInt32() : 0,
                        Frame = r.TryGetProperty("frame", out var fEl) ? fEl.GetInt32() : 0,
                    });
                }
            }
            OnPropertyChanged(nameof(HasBatchFaceScanItems));
            StatusBanner = Loc.F("Face.BatchScanDoneBanner", BatchFaceScanItems.Count);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Face.ActionFailed"], ex);
        }
        finally
        {
            IsFaceBusy = false;
        }
    }

    public void ApplyFaceMatchArtistToSelected(FaceScanMatch? match)
    {
        if (match is null || ActiveSource is null || SelectedSegment is null) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        SelectedSegment.Artist = match.SuggestedArtist;
        if (!SelectedSegment.Roles.Any(r => r.Name.Equals(match.DisplayName, StringComparison.OrdinalIgnoreCase)))
        {
            var roleType = string.Equals(SelectedSegment.Kind, "award", StringComparison.OrdinalIgnoreCase)
                ? "winner"
                : (string.Equals(SelectedSegment.Kind, "mc", StringComparison.OrdinalIgnoreCase) ? "mc" : "performer");
            SelectedSegment.Roles.Add(new ParticipantRole { Name = match.DisplayName, Role = roleType });
        }
        SelectedSegment.SyncBackToModel();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        RefreshSelectedEvidenceBadges();
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
        JumpToFrame(match.Frame);
    }

    public void ApplySingleBatchFaceMatch(BatchFaceScanItem? item)
    {
        if (item is null || ActiveSource is null) return;
        var row = AllSegments.FirstOrDefault(s => s.Id == item.SegmentId);
        if (row is null) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        if (!string.IsNullOrWhiteSpace(item.SuggestedArtist))
            row.Artist = item.SuggestedArtist;
        if (!string.IsNullOrWhiteSpace(item.PersonName)
            && !row.Roles.Any(r => r.Name.Equals(item.PersonName, StringComparison.OrdinalIgnoreCase)))
        {
            var roleType = string.Equals(row.Kind, "award", StringComparison.OrdinalIgnoreCase)
                ? "winner"
                : (string.Equals(row.Kind, "mc", StringComparison.OrdinalIgnoreCase) ? "mc" : "performer");
            row.Roles.Add(new ParticipantRole { Name = item.PersonName, Role = roleType });
        }
        row.SyncBackToModel();
        SelectedSegment = row;
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
        if (item.Frame > 0)
            JumpToFrame(item.Frame);
    }

    [RelayCommand]
    private void ApplyAllBatchFaceMatches()
    {
        if (ActiveSource is null || BatchFaceScanItems.Count == 0) return;
        CurrentUndoRedo.Record(ActiveSource.Segments);
        var byId = AllSegments.ToDictionary(s => s.Id, StringComparer.Ordinal);
        var applied = 0;
        foreach (var item in BatchFaceScanItems)
        {
            if (!byId.TryGetValue(item.SegmentId, out var row))
                continue;
            if (!string.IsNullOrWhiteSpace(item.SuggestedArtist))
                row.Artist = item.SuggestedArtist;
            if (!string.IsNullOrWhiteSpace(item.PersonName)
                && !row.Roles.Any(r => r.Name.Equals(item.PersonName, StringComparison.OrdinalIgnoreCase)))
            {
                var roleType = string.Equals(row.Kind, "award", StringComparison.OrdinalIgnoreCase)
                    ? "winner"
                    : (string.Equals(row.Kind, "mc", StringComparison.OrdinalIgnoreCase) ? "mc" : "performer");
                row.Roles.Add(new ParticipantRole { Name = item.PersonName, Role = roleType });
            }
            row.SyncBackToModel();
            applied++;
        }
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        RefreshSelectedEvidenceBadges();
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
        StatusBanner = Loc.F("Face.BatchAppliedBanner", applied);
    }

    [RelayCommand]
    private async Task PreviewSetlistSyncAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = Loc["Status.ImportVideoFirst"];
            return;
        }
        if (string.IsNullOrWhiteSpace(SetlistInputText))
            return;

        IsSetlistBusy = true;
        SetlistPreviewItems.Clear();
        try
        {
            // Pass raw text directly to the upgraded smart Python parser (supports CSV, TSV, numbered lists, en/em-dash & pipes)
            var tempSetlist = Path.Combine(ActiveSource.WorkspaceDir, "setlist-input.txt");
            await File.WriteAllTextAsync(tempSetlist, SetlistInputText, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            using var doc = await _sidecar.ReconcileSetlistAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, tempSetlist);
            var root = doc.RootElement;
            var segMap = ActiveSource.Segments.ToDictionary(s => s.Id, s => s.DisplayTitle, StringComparer.Ordinal);
            if (root.TryGetProperty("matched", out var mArr) && mArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var m in mArr.EnumerateArray())
                {
                    var segId = m.TryGetProperty("segment_id", out var sidEl) ? sidEl.GetString() ?? "" : "";
                    SetlistPreviewItems.Add(new SetlistMatchPreviewItem
                    {
                        Order = m.TryGetProperty("setlist_order", out var oEl) ? oEl.GetInt32() : 0,
                        Artist = m.TryGetProperty("artist", out var aEl) ? aEl.GetString() ?? "" : "",
                        Title = m.TryGetProperty("title", out var tEl) ? tEl.GetString() ?? "" : "",
                        SegmentId = segId,
                        CurrentSegmentTitle = segMap.GetValueOrDefault(segId, segId),
                        Score = m.TryGetProperty("score", out var scEl) ? scEl.GetDouble() : 0.0,
                        MatchMethod = m.TryGetProperty("match_method", out var mmEl) && mmEl.ValueKind == JsonValueKind.String ? mmEl.GetString() ?? "fuzzy" : "fuzzy",
                        IsMatched = true,
                    });
                }
            }
            if (root.TryGetProperty("missing", out var misArr) && misArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var ms in misArr.EnumerateArray())
                {
                    SetlistPreviewItems.Add(new SetlistMatchPreviewItem
                    {
                        Order = ms.TryGetProperty("order", out var oEl) ? oEl.GetInt32() : 0,
                        Artist = ms.TryGetProperty("artist", out var aEl) ? aEl.GetString() ?? "" : "",
                        Title = ms.TryGetProperty("title", out var tEl) ? tEl.GetString() ?? "" : "",
                        IsMatched = false,
                    });
                }
            }
            var mc = root.TryGetProperty("matched_count", out var mcEl) ? mcEl.GetInt32() : 0;
            var tot = root.TryGetProperty("total_setlist", out var totEl) ? totEl.GetInt32() : SetlistPreviewItems.Count;
            SetlistSummaryText = Loc.F("Setlist.PreviewSummary", mc, tot);
        }
        catch (Exception ex)
        {
            RecordError(Loc["Setlist.SyncFailed"], ex);
        }
        finally
        {
            IsSetlistBusy = false;
        }
    }

    [RelayCommand]
    private void ApplySetlistMatches()
    {
        if (ActiveSource is null) return;
        var matched = SetlistPreviewItems.Where(x => x.IsMatched && !string.IsNullOrWhiteSpace(x.SegmentId)).ToList();
        if (matched.Count == 0) return;

        CurrentUndoRedo.Record(ActiveSource.Segments);
        var byId = AllSegments.ToDictionary(s => s.Id, StringComparer.Ordinal);
        foreach (var item in matched)
        {
            if (byId.TryGetValue(item.SegmentId, out var row))
            {
                if (!string.IsNullOrWhiteSpace(item.Artist))
                    row.Artist = item.Artist;
                if (!string.IsNullOrWhiteSpace(item.Title))
                    row.Title = item.Title;
                row.SyncBackToModel();
            }
        }
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
        ShowSetlistOverlay = false;
        StatusBanner = Loc.F("Setlist.AppliedBanner", matched.Count);
    }

    private void RebuildSegmentViewModels()
    {
        var selectedIds = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Id).ToHashSet(StringComparer.Ordinal);
        if (selectedIds.Count == 0 && ActiveSource is { SelectedClipIds.Count: > 0 })
            selectedIds = new HashSet<string>(ActiveSource.SelectedClipIds, StringComparer.Ordinal);
        var prevSelectedId = SelectedSegment?.Id ?? ActiveSource?.ViewState.SelectedSegmentId;

        AllSegments.Clear();
        AvailableStageIds.Clear();
        AvailableStageIds.Add("");

        if (ActiveSource is not null)
        {
            foreach (var seg in ActiveSource.Segments)
            {
                if (seg.Kind is "stage" or "encore")
                    AvailableStageIds.Add(seg.Id);

                var vm = new SegmentRowViewModel(seg, selectedIds.Contains(seg.Id));
                vm.PropertyChanged += (_, args) =>
                {
                    if (args.PropertyName == nameof(SegmentRowViewModel.IsSelectedForExport))
                    {
                        SyncSelectionCounts();
                        RefreshFilenamePreviews();
                    }
                    else if (args.PropertyName is nameof(SegmentRowViewModel.Artist)
                             or nameof(SegmentRowViewModel.Title)
                             or nameof(SegmentRowViewModel.FilenameLabel)
                             or nameof(SegmentRowViewModel.Kind)
                             or nameof(SegmentRowViewModel.EventName))
                    {
                        RefreshFilenamePreviews();
                        if (args.PropertyName == nameof(SegmentRowViewModel.Kind))
                        {
                            RaiseSelectedKindPropertiesChanged();
                            OnPropertyChanged(nameof(TimelineSegments));
                        }
                    }
                };
                AllSegments.Add(vm);
            }
        }

        ApplySegmentFilter();
        SelectedSegment = AllSegments.FirstOrDefault(s => s.Id == prevSelectedId) ?? AllSegments.FirstOrDefault();
        SyncSelectionCounts();
        OnPropertyChanged(nameof(HasMcSegments));
        OnPropertyChanged(nameof(McMergeButtonText));
        OnPropertyChanged(nameof(ClipsTabLabel));
    }

    private void ApplySegmentFilter()
    {
        FilteredSegments.Clear();
        foreach (var row in AllSegments)
        {
            var kindOk = SegmentFilterKind == "all" ||
                         string.Equals(row.Kind, SegmentFilterKind, StringComparison.OrdinalIgnoreCase);
            var queryOk = string.IsNullOrWhiteSpace(SegmentSearchQuery) ||
                          row.DisplayTitle.Contains(SegmentSearchQuery, StringComparison.OrdinalIgnoreCase) ||
                          row.ArtistAliases.Contains(SegmentSearchQuery, StringComparison.OrdinalIgnoreCase) ||
                          row.Id.Contains(SegmentSearchQuery, StringComparison.OrdinalIgnoreCase);
            var modeOk = ShowKeptRangesMode || !row.IsSelectedForExport || row.Kind == "ad";
            if (kindOk && queryOk && modeOk)
                FilteredSegments.Add(row);
        }
        SyncSelectionCounts();
    }

    private void SyncSelectionCounts()
    {
        var selectedIds = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Id).ToHashSet(StringComparer.Ordinal);
        _selectedExportIds = selectedIds;
        var total = selectedIds.Count;
        TotalSelectedExportCount = total;
        OnPropertyChanged(nameof(IsSelectedKept));
        OnPropertyChanged(nameof(SelectedSegmentTitleSummary));
        OnPropertyChanged(nameof(SelectedExportIds));
        OnPropertyChanged(nameof(SelectedKeepSummaryText));
        OnPropertyChanged(nameof(AllVisibleSelected));
        OnPropertyChanged(nameof(SelectedCountText));
        OnPropertyChanged(nameof(TotalKeptDurationText));
        OnPropertyChanged(nameof(ExportStageActionText));
        OnPropertyChanged(nameof(ExportNowButtonText));
        OnPropertyChanged(nameof(HasMcSegments));
        OnPropertyChanged(nameof(McMergeButtonText));
        OnPropertyChanged(nameof(ClipsTabLabel));
        if (ActiveSource is not null)
            ActiveSource.SelectedClipIds = selectedIds.ToList();
    }

    private void RefreshFilenamePreviews()
    {
        var prevCts = _filenameRefreshCts;
        var cts = new CancellationTokenSource();
        _filenameRefreshCts = cts;
        SafeCancel(prevCts);
        prevCts?.Dispose();

        if (ActiveSource is null)
        {
            FilenamePreviews.Clear();
            return;
        }

        var src = ActiveSource;
        var vCodec = SelectedVideoCodec;
        var aCodec = SelectedAudioCodec;
        var tmpl = FilenameTemplate;
        var bDate = BroadcastDate;
        var relTag = ReleaseTag;
        var evName = EventName;
        var container = OutputContainer;
        var outDir = OutputDirectory;

        foreach (var row in AllSegments)
        {
            var (name, _) = NamingEngine.Render(src, row.Model, vCodec, aCodec, tmpl, bDate, relTag, evName, container);
            row.RenderedFileName = name;
        }

        var selectedModels = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Model.DeepClone()).ToList();
        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(250, cts.Token);
                var batch = NamingEngine.PreviewBatch(
                    src, selectedModels, vCodec, aCodec, tmpl, outDir, bDate, relTag, evName, container);
                if (cts.IsCancellationRequested) return;
                Dispatcher.UIThread.Post(() =>
                {
                    if (cts.IsCancellationRequested) return;
                    FilenamePreviews.Clear();
                    var conflictIds = new HashSet<string>(StringComparer.Ordinal);
                    foreach (var item in batch)
                    {
                        FilenamePreviews.Add(item);
                        if (item.HasConflict)
                            conflictIds.Add(item.ClipId);
                    }
                    foreach (var row in AllSegments)
                        row.HasNameConflict = conflictIds.Contains(row.Id);
                });
            }
            catch (OperationCanceledException) { }
            catch { }
        }, cts.Token);
    }

    private void AutoSaveProjectSafe()
    {
        if (SuppressAutoSave)
            return;
        try
        {
            SyncProjectSnapshot();
            ProjectStorage.Save(Project, ProjectStorage.DefaultAutoSavePath);
            AutoSaveStatusText = Loc.F("Status.AutoSavedAt", DateTime.Now.ToString("HH:mm"));
            OnPropertyChanged(nameof(HasAutoSaveSession));
        }
        catch { }
    }

    private static double? ParseRationalFps(string? expr)
    {
        if (string.IsNullOrWhiteSpace(expr)) return null;
        var parts = expr.Split('/');
        if (parts.Length == 2
            && double.TryParse(parts[0], NumberStyles.Any, CultureInfo.InvariantCulture, out var num)
            && double.TryParse(parts[1], NumberStyles.Any, CultureInfo.InvariantCulture, out var den)
            && den > 0 && num > 0)
        {
            var fps = num / den;
            return fps is > 1.0 and < 240.0 ? fps : null;
        }
        if (double.TryParse(expr, NumberStyles.Any, CultureInfo.InvariantCulture, out var raw) && raw is > 1.0 and < 240.0)
            return raw;
        return null;
    }

    private static int ParseBitrateKbps(JsonElement obj)
    {
        if (!obj.TryGetProperty("bit_rate", out var el)) return 0;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var n) && n > 0)
            return (int)Math.Round(n / 1000.0);
        if (el.ValueKind == JsonValueKind.String &&
            double.TryParse(el.GetString(), NumberStyles.Any, CultureInfo.InvariantCulture, out var s) && s > 0)
            return (int)Math.Round(s / 1000.0);
        return 0;
    }

    private static void TryCollectEvidenceTicks(string rawJson, List<double> ticks)
    {
        try
        {
            using var doc = JsonDocument.Parse(rawJson);
            if (doc.RootElement.TryGetProperty("hits", out var hits) && hits.ValueKind == JsonValueKind.Array)
            {
                foreach (var h in hits.EnumerateArray())
                {
                    if (h.TryGetProperty("seconds", out var s) && s.TryGetDouble(out var sec))
                        ticks.Add(sec);
                }
            }
        }
        catch { }
    }

    private static string SanitizeId(string text)
    {
        var chars = text.Where(c => char.IsLetterOrDigit(c) || c == '-' || c == '_').Take(24).ToArray();
        return chars.Length > 0 ? new string(chars) : "source";
    }

    [RelayCommand]
    private void OpenOutputDirectory()
    {
        if (!TryEnsureOutputDirectory(out var dir)) return;
        OpenPathInOs(dir);
    }

    [RelayCommand]
    private void OpenFilePath(string? path)
    {
        if (!string.IsNullOrWhiteSpace(path) && (File.Exists(path) || Directory.Exists(path)))
            OpenPathInOs(path);
    }

    [RelayCommand]
    private void RevealFile(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return;
        if (File.Exists(path))
        {
            try
            {
                if (OperatingSystem.IsMacOS())
                    Process.Start("open", ["-R", path]);
                else if (OperatingSystem.IsWindows())
                    Process.Start(new ProcessStartInfo("explorer", $"/select,\"{path}\"") { UseShellExecute = true });
                else
                    OpenPathInOs(Path.GetDirectoryName(path) ?? path);
            }
            catch { }
        }
        else
        {
            var dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrWhiteSpace(dir) && Directory.Exists(dir))
                OpenPathInOs(dir);
        }
    }

    private static void OpenPathInOs(string path)
    {
        try
        {
            if (OperatingSystem.IsMacOS())
                Process.Start("open", [path]);
            else if (OperatingSystem.IsWindows())
                Process.Start(new ProcessStartInfo("explorer", $"\"{path}\"") { UseShellExecute = true });
            else
                Process.Start("xdg-open", [path]);
        }
        catch { }
    }

    partial void OnRecordXServerUrlChanged(string value) => SaveAppSettingsSafe();

    partial void OnSelectedRecordXJobChanged(RecordXLiveJobItem? value) =>
        OnPropertyChanged(nameof(HasSelectedRecordXJob));

    [RelayCommand]
    private async Task RefreshRecordXJobsAsync()
    {
        if (!Edition.EnableRecordXBridge || IsRecordXSyncing)
            return;
        IsRecordXSyncing = true;
        try
        {
            var server = string.IsNullOrWhiteSpace(RecordXServerUrl)
                ? "http://127.0.0.1:8765"
                : RecordXServerUrl.Trim();
            using var doc = await _sidecar.ListRecordXJobsAsync(server);
            var root = doc.RootElement;
            RecordXLiveJobs.Clear();
            var nodes = new List<string>();
            if (root.TryGetProperty("nodes", out var nodesEl) && nodesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var n in nodesEl.EnumerateArray())
                {
                    var s = n.GetString();
                    if (!string.IsNullOrWhiteSpace(s)) nodes.Add(s);
                }
            }
            if (root.TryGetProperty("jobs", out var jobsEl) && jobsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in jobsEl.EnumerateArray())
                {
                    var id = item.TryGetProperty("id", out var idEl) ? idEl.GetString() ?? "" : "";
                    if (string.IsNullOrWhiteSpace(id)) continue;
                    var node = item.TryGetProperty("node", out var nEl) ? nEl.GetString() ?? "local" : "local";
                    var title = item.TryGetProperty("title", out var tEl) ? tEl.GetString() ?? id : id;
                    var ch = item.TryGetProperty("channelName", out var cEl) ? cEl.GetString() ?? "" : "";
                    var state = item.TryGetProperty("state", out var sEl) ? sEl.GetString() ?? "" : "";
                    var isActive = item.TryGetProperty("isActive", out var aEl) && aEl.GetBoolean();
                    var broadcast = item.TryGetProperty("broadcast", out var bEl) && bEl.ValueKind == JsonValueKind.True;
                    var ext = item.TryGetProperty("ext", out var eEl) ? eEl.GetString() ?? (broadcast ? "ts" : "mkv") : (broadcast ? "ts" : "mkv");
                    var size = item.TryGetProperty("size", out var szEl) && szEl.ValueKind == JsonValueKind.Number ? szEl.GetInt64() : 0L;
                    var cap = item.TryGetProperty("captured", out var capEl) && capEl.ValueKind == JsonValueKind.Number ? capEl.GetDouble() : 0.0;
                    var hasFile = item.TryGetProperty("hasFile", out var hfEl) && hfEl.ValueKind == JsonValueKind.True;
                    RecordXLiveJobs.Add(new RecordXLiveJobItem(id, node, title, ch, state, isActive, broadcast, ext, size, cap, hasFile));
                }
            }
            OnPropertyChanged(nameof(HasRecordXJobs));
            SelectedRecordXJob = RecordXLiveJobs.FirstOrDefault(j => j.IsActive) ?? RecordXLiveJobs.FirstOrDefault();
            var nodeLabel = nodes.Count > 0 ? "Mac, " + string.Join(", ", nodes) : "Mac";
            RecordXStatusText = RecordXLiveJobs.Count > 0
                ? Loc.F("RecordX.StatusFound", RecordXLiveJobs.Count, nodeLabel)
                : Loc["RecordX.Empty"];
            StatusBanner = RecordXStatusText;
        }
        catch (Exception ex)
        {
            RecordXStatusText = ex.Message;
            RecordError(Loc["RecordX.Title"], ex);
        }
        finally
        {
            IsRecordXSyncing = false;
        }
    }

    [RelayCommand]
    private async Task LoadRecordXJobAsync()
    {
        if (!Edition.EnableRecordXBridge || SelectedRecordXJob is null || IsRecordXSyncing)
            return;
        var job = SelectedRecordXJob;
        var server = string.IsNullOrWhiteSpace(RecordXServerUrl)
            ? "http://127.0.0.1:8765"
            : RecordXServerUrl.Trim();
        var existing = Sources.FirstOrDefault(s =>
            string.Equals(s.RecordXJobId, job.Id, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(string.IsNullOrWhiteSpace(s.RecordXNode) ? "local" : s.RecordXNode, job.Node, StringComparison.OrdinalIgnoreCase));
        if (existing is not null)
        {
            ActiveSource = existing;
            CurrentStage = WorkspaceStage.Cut;
            await SyncActiveLiveSourceAsync();
            return;
        }

        IsRecordXSyncing = true;
        try
        {
            var liveDir = Path.Combine(_sidecar.Options.RepositoryRoot, ".autocut-work", "live");
            Directory.CreateDirectory(liveDir);
            var safeNode = SanitizeId(job.Node);
            var ext = string.IsNullOrWhiteSpace(job.Ext) ? (job.Broadcast ? "ts" : "mkv") : job.Ext.TrimStart('.');
            var destPath = Path.Combine(liveDir, $"{safeNode}_{job.Id}.{ext}");
            using var syncDoc = await _sidecar.SyncRecordXSnapshotAsync(server, job.Id, destPath, job.Node);
            var root = syncDoc.RootElement;
            var added = root.TryGetProperty("added_bytes", out var aEl) ? aEl.GetInt64() : 0L;
            var total = root.TryGetProperty("total_bytes", out var tEl) ? tEl.GetInt64() : 0L;
            var state = root.TryGetProperty("state", out var stEl) ? stEl.GetString() ?? job.State : job.State;
            var syncedPath = root.TryGetProperty("file_path", out var fpEl) ? fpEl.GetString() ?? destPath : destPath;

            IsRecordXSyncing = false;
            await ImportMediaFileAsync(syncedPath);
            if (ActiveSource is not null && string.Equals(ActiveSource.FilePath, syncedPath, StringComparison.Ordinal))
            {
                ActiveSource.DisplayName = $"[LIVE] {job.Title}";
                ActiveSource.RecordXServerUrl = server;
                ActiveSource.RecordXNode = job.Node;
                ActiveSource.RecordXJobId = job.Id;
                ActiveSource.RecordXState = state;
                ActiveSource.IsLiveRecordingSource = true;
                if (job.Broadcast || string.Equals(ext, "ts", StringComparison.OrdinalIgnoreCase))
                {
                    // Default to lossless 188-byte TS packet copy so EIT, BML, ARIB captions, and audio stay intact.
                    SelectedVideoCodec = "stream-copy";
                    OutputContainer = "auto";
                    SelectedAudioCodec = "copy";
                }
                OnPropertyChanged(nameof(CanSyncActiveLiveSource));
                AutoSaveProjectSafe();
            }
            var mbAdded = added / (1024.0 * 1024.0);
            var mbTotal = total / (1024.0 * 1024.0);
            RecordXStatusText = added > 0
                ? Loc.F("RecordX.StatusSynced", mbAdded, mbTotal, state)
                : Loc.F("RecordX.StatusNoNew", mbTotal, state);
            StatusBanner = RecordXStatusText;
        }
        catch (Exception ex)
        {
            RecordXStatusText = ex.Message;
            RecordError(Loc["RecordX.Title"], ex);
        }
        finally
        {
            IsRecordXSyncing = false;
        }
    }

    [RelayCommand]
    private async Task SyncActiveLiveSourceAsync()
    {
        if (!Edition.EnableRecordXBridge || ActiveSource is null || !ActiveSource.IsLiveRecordingSource || IsRecordXSyncing)
            return;
        var src = ActiveSource;
        var server = string.IsNullOrWhiteSpace(src.RecordXServerUrl)
            ? (string.IsNullOrWhiteSpace(RecordXServerUrl) ? "http://127.0.0.1:8765" : RecordXServerUrl.Trim())
            : src.RecordXServerUrl.Trim();
        IsRecordXSyncing = true;
        try
        {
            using var syncDoc = await _sidecar.SyncRecordXSnapshotAsync(server, src.RecordXJobId, src.FilePath, src.RecordXNode);
            var root = syncDoc.RootElement;
            var added = root.TryGetProperty("added_bytes", out var aEl) ? aEl.GetInt64() : 0L;
            var total = root.TryGetProperty("total_bytes", out var tEl) ? tEl.GetInt64() : 0L;
            var state = root.TryGetProperty("state", out var stEl) ? stEl.GetString() ?? src.RecordXState : src.RecordXState;
            src.RecordXState = state;
            var mbAdded = added / (1024.0 * 1024.0);
            var mbTotal = total / (1024.0 * 1024.0);

            if (added <= 0)
            {
                RecordXStatusText = Loc.F("RecordX.StatusNoNew", mbTotal, state);
                StatusBanner = RecordXStatusText;
                return;
            }

            // Invalidate cached frame index so InspectAsync reflects the newly appended bytes
            var indexPath = Path.Combine(src.WorkspaceDir, "index.json");
            if (File.Exists(indexPath))
                File.Delete(indexPath);

            var savedFrame = CurrentFrame;
            var savedSeconds = CurrentSeconds;
            var oldFrameCount = src.FrameCount;

            using var inspectDoc = await _sidecar.InspectAsync(src.FilePath, src.WorkspaceDir, src.VideoStreamIndex);
            var iRoot = inspectDoc.RootElement;
            var newFrameCount = iRoot.GetProperty("frame_count").GetInt32();
            var newDuration = iRoot.GetProperty("duration").GetDouble();
            src.SourceSize = new FileInfo(src.FilePath).Length;
            src.SourceFingerprint = iRoot.GetProperty("source_fingerprint").GetString() ?? src.SourceFingerprint;
            src.EndPts = iRoot.GetProperty("end_pts").GetInt64();
            src.FrameCount = newFrameCount;
            src.DurationSeconds = newDuration;

            // Preserve all existing user-edited segments and chapters; extend tail only.
            if (newFrameCount > oldFrameCount)
            {
                if (src.Segments.Count > 0)
                {
                    var last = src.Segments[^1];
                    if (string.Equals(last.Kind, "unclassified", StringComparison.OrdinalIgnoreCase))
                    {
                        last.EndFrame = newFrameCount;
                        last.EndSeconds = newDuration;
                    }
                    else
                    {
                        var startSec = TimelineOperations.FrameToSeconds(last.EndFrame, newFrameCount, newDuration);
                        src.Segments.Add(new SegmentItem
                        {
                            Id = $"live-{Guid.NewGuid().ToString("N")[..6]}",
                            Kind = "unclassified",
                            Title = "",
                            StartFrame = last.EndFrame,
                            EndFrame = newFrameCount,
                            StartSeconds = startSec,
                            EndSeconds = newDuration,
                            State = "needs_review"
                        });
                    }
                }
                else
                {
                    src.Segments = TimelineOperations.CreateManualTimeline(newFrameCount, newDuration);
                }
            }

            RebuildSegmentViewModels();
            CurrentFrame = Math.Clamp(savedFrame, 0, Math.Max(0, newFrameCount - 1));
            CurrentSeconds = Math.Clamp(savedSeconds, 0, Math.Max(0, newDuration));
            if (HasLocalVideoFile)
            {
                _player.LoadFile(src.FilePath, CurrentSeconds);
                _ = LoadSourceVisualsAsync(src);
            }
            OnPropertyChanged(nameof(TimelineSegments));
            OnPropertyChanged(nameof(ActiveFrameCount));
            OnPropertyChanged(nameof(ActiveDurationSeconds));
            OnPropertyChanged(nameof(ActiveSourceTotalDuration));
            OnPropertyChanged(nameof(CurrentFrameSummary));
            AutoSaveProjectSafe();

            RecordXStatusText = Loc.F("RecordX.StatusSynced", mbAdded, mbTotal, state);
            StatusBanner = RecordXStatusText;
        }
        catch (Exception ex)
        {
            RecordXStatusText = ex.Message;
            RecordError(Loc["RecordX.SyncNew"], ex);
        }
        finally
        {
            IsRecordXSyncing = false;
        }
    }

    private static void SafeCancel(CancellationTokenSource? cts)
    {
        if (cts is null) return;
        try { cts.Cancel(); }
        catch (ObjectDisposedException) { }
    }

    public void Dispose()
    {
        AutoSaveProjectSafe();
        StopFallbackPlayTimer();
        CancellationTokenSource? aCts;
        CancellationTokenSource? iCts;
        lock (_ctsLock)
        {
            aCts = _analysisCts;
            iCts = _installCts;
        }
        SafeCancel(aCts);
        SafeCancel(iCts);
        SafeCancel(_filenameRefreshCts);
        _queueService.CancelCurrentRun();
        _player.Dispose();
    }
}
