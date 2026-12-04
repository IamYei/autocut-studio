using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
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
    private readonly UndoRedoManager<List<SegmentItem>> _undoRedo;
    private CancellationTokenSource? _analysisCts;
    private string? _projectFilePath;

    // Navigation & Shell state
    [ObservableProperty] private WorkspaceStage _currentStage = WorkspaceStage.Source;
    [ObservableProperty] private bool _isDarkTheme = true;
    [ObservableProperty] private LanguageOption _selectedLanguage;
    [ObservableProperty] private bool _isBusy;
    [ObservableProperty] private string _statusBanner = "Ready";
    [ObservableProperty] private string _activeTaskPhase = "";
    [ObservableProperty] private bool _showShortcutsOverlay;
    [ObservableProperty] private bool _showLicensesOverlay;
    [ObservableProperty] private bool _showDiagnosticsOverlay;

    // Environment Doctor & Diagnostics state
    [ObservableProperty] private bool _hasEnvWarning;
    [ObservableProperty] private string _envWarningBanner = "";
    [ObservableProperty] private string _envFullDetails = "Click 'Check Environment' to inspect Python, FFmpeg, and ONNX Runtime.";
    [ObservableProperty] private string _lastErrorDetails = "";
    [ObservableProperty] private bool _isInstallingDeps;
    [ObservableProperty] private string _pythonExecutablePath = "";

    // Project & Multi-Source Event state
    [ObservableProperty] private ProjectDocument _project = new();
    [ObservableProperty] private EventSource? _activeSource;
    [ObservableProperty] private string _selectedProgramPreset = "auto";
    [ObservableProperty] private string _eventName = "Untitled K-Pop Broadcast";
    [ObservableProperty] private string _broadcastDate = DateTime.Now.ToString("yyMMdd");
    [ObservableProperty] private string _activeSourceBroadcastPrefix = "";
    [ObservableProperty] private bool _activeSourceNoAudio;

    // Cut Stage Playback & Timeline state
    [ObservableProperty] private int _currentFrame;
    [ObservableProperty] private double _currentSeconds;
    [ObservableProperty] private double _zoomLevel = 1.0;
    [ObservableProperty] private bool _isPlaying;
    [ObservableProperty] private bool _isLooping;
    [ObservableProperty] private bool _deinterlacePreview = true;
    [ObservableProperty] private SegmentRowViewModel? _selectedSegment;
    [ObservableProperty] private string _segmentFilterKind = "all";
    [ObservableProperty] private string _segmentSearchQuery = "";
    [ObservableProperty] private Bitmap? _currentFrameBitmap;
    [ObservableProperty] private Bitmap? _cutLastKeptBitmap;
    [ObservableProperty] private Bitmap? _cutFirstExcludedBitmap;
    [ObservableProperty] private double[]? _waveformPeaks;
    [ObservableProperty] private IReadOnlyList<double> _evidenceTicksSeconds = Array.Empty<double>();
    [ObservableProperty] private int _selectedInspectorTab;
    [ObservableProperty] private string _newRoleName = "";
    [ObservableProperty] private string _newRoleType = "performer";
    [ObservableProperty] private string _newChapterTitle = "";
    [ObservableProperty] private string _newChapterKind = "song";
    [ObservableProperty] private string _newTagKey = "";
    [ObservableProperty] private string _newTagValue = "";

    // Output Setup & Naming Studio state
    [ObservableProperty] private string _outputDirectory = "";
    [ObservableProperty] private string _selectedVideoCodec = "hevc-smart";
    [ObservableProperty] private string _selectedAudioCodec = "aac";
    [ObservableProperty] private string _outputContainer = "auto";
    [ObservableProperty] private string _exportUnit = "segment";
    [ObservableProperty] private bool _excludeTruncatedEncore = true;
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
    [ObservableProperty] private int _hiddenSelectedExportCount;

    // Extras: Setlist, Face Library, Internal Dev Tools
    [ObservableProperty] private string _setlistSummary = "Import an official setlist CSV to reconcile missing or extra stages.";
    [ObservableProperty] private string _faceLibraryPath = "";
    [ObservableProperty] private string _faceModelsDir = "";
    [ObservableProperty] private string _internalDatasetOutputDir = "";
    [ObservableProperty] private string _lastCollagePath = "";

    public ObservableCollection<EventSource> Sources { get; } = new();
    public ObservableCollection<SegmentRowViewModel> AllSegments { get; } = new();
    public ObservableCollection<SegmentRowViewModel> FilteredSegments { get; } = new();
    public ObservableCollection<FilmstripTile> FilmstripTiles { get; } = new();
    public ObservableCollection<FilmstripItemViewModel> FilmstripItems { get; } = new();
    public ObservableCollection<AudioStreamInfo> ActiveAudioStreams { get; } = new();
    public ObservableCollection<string> AvailableStageIds { get; } = new();
    public ObservableCollection<ProgressEvent> ProgressLog { get; } = new();
    public ObservableCollection<SetlistEntry> SetlistEntries { get; } = new();
    public ObservableCollection<NamingPreset> NamingPresets { get; } = new();
    public ObservableCollection<FilenamePreviewItem> FilenamePreviews { get; } = new();
    public ObservableCollection<ExportPlanJob> PlannedJobs { get; } = new();
    public ObservableCollection<ExportQueueItem> ExportQueue { get; } = new();
    public ObservableCollection<FaceScanMatch> FaceMatches { get; } = new();

    public IReadOnlyList<LanguageOption> Languages => LocalizationService.SupportedLanguages;
    public IReadOnlyList<LicenseEntry> Licenses => LicenseCatalog.All;

    public IReadOnlyList<string> ProgramPresets { get; } =
        ["auto", "weekly-music", "inkigayo", "music-bank", "gayo-festival", "award-show", "concert-festival", "generic"];

    public IReadOnlyList<string> SegmentKinds { get; } =
        ["stage", "encore", "mc", "interview", "award", "vcr", "intro", "chart", "promo", "ad", "red_carpet", "other", "unclassified"];

    public IReadOnlyList<string> ChapterKinds { get; } =
        ["song", "intro", "interlude", "nomination", "reveal", "speech", "outro"];

    public IReadOnlyList<string> ParticipantRoleTypes { get; } =
        ["performer", "winner", "presenter", "mc", "cameo", "mentioned"];

    public IReadOnlyList<string> VideoCodecs { get; } =
        ["hevc-smart", "mpeg2-smart", "stream-copy", "hevc-videotoolbox", "h264", "ffv1"];

    public IReadOnlyList<string> AudioCodecs { get; } = ["aac", "flac"];
    public IReadOnlyList<string> OutputContainers => NamingEngine.SupportedContainers;
    public IReadOnlyList<string> CollageGrids { get; } = ["3x3", "4x3", "4x4", "5x4", "5x5"];
    public IReadOnlyList<string> CollageThemes { get; } = ["studio-dark", "studio-light", "cinema"];
    public IReadOnlyList<string> NamingTokens => NamingEngine.SupportedTokens;

    public PlayerCapabilities PlayerCapabilities => _player.Capabilities;
    public LibMpvPlayer Player => _player;

    // Stage & Safe Empty-State Computed Properties
    public bool IsSourceStage => CurrentStage == WorkspaceStage.Source;
    public bool IsCutStage => CurrentStage == WorkspaceStage.Cut;
    public bool IsOutputSetupStage => CurrentStage == WorkspaceStage.OutputSetup;
    public bool IsOutputStage => CurrentStage == WorkspaceStage.Output;
    public bool HasSources => Sources.Count > 0;
    public bool HasSelectedSegment => SelectedSegment is not null;
    public string? SelectedSegmentId => SelectedSegment?.Id;
    public int ActiveFrameCount => Math.Max(1, ActiveSource?.FrameCount ?? 1);
    public double ActiveDurationSeconds => ActiveSource is { DurationSeconds: > 0 } ? ActiveSource.DurationSeconds : 1.0;

    public bool HasLocalVideoFile =>
        ActiveSource is not null &&
        !string.IsNullOrWhiteSpace(ActiveSource.FilePath) &&
        !ActiveSource.FilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase) &&
        File.Exists(ActiveSource.FilePath);

    public bool ShouldShowNativeVideoHost => HasLocalVideoFile && PlayerCapabilities.HardwareDecodeAvailable;
    public bool ShowDemoPreviewCard => HasSources && !HasLocalVideoFile && CurrentFrameBitmap is null;
    public bool HasFilmstripItems => FilmstripItems.Count > 0;
    public bool HasLastError => !string.IsNullOrWhiteSpace(LastErrorDetails);
    public bool HasLastCollage => !string.IsNullOrWhiteSpace(LastCollagePath) && File.Exists(LastCollagePath);
    public bool CanUndo => _undoRedo.CanUndo;
    public bool CanRedo => _undoRedo.CanRedo;

    public string ResolvedContainerExt =>
        "." + NamingEngine.ResolveContainerExtension(ActiveSource?.FilePath, OutputContainer, SelectedVideoCodec);

    public string ResolvedContainerHint
    {
        get
        {
            var ext = ResolvedContainerExt;
            if (SelectedVideoCodec is "ffv1" or "hevc-smart" or "mpeg2-smart")
                return $"{ext} ({SelectedVideoCodec} -> MKV)";
            if (OutputContainer.Equals("auto", StringComparison.OrdinalIgnoreCase))
                return $"Auto -> {ext}";
            return $"{ext} (Manual)";
        }
    }

    public int CompletedQueueCount => ExportQueue.Count(q => q.Status == ExportTaskStatus.Completed);
    public int FailedQueueCount => ExportQueue.Count(q => q.Status == ExportTaskStatus.Failed);
    public int PendingQueueCount => ExportQueue.Count(q => q.Status is ExportTaskStatus.Queued or ExportTaskStatus.Running or ExportTaskStatus.Interrupted);
    public int CollageQueueCount => ExportQueue.Count(q => !string.IsNullOrWhiteSpace(q.CollagePath));

    public string CurrentTimecodeText =>
        TimeSpan.FromSeconds(Math.Clamp(double.IsFinite(CurrentSeconds) ? CurrentSeconds : 0, 0, 864000)).ToString(@"hh\:mm\:ss\.fff");

    public string CurrentFrameSummary => ActiveSource is null
        ? "#0 / 0"
        : $"#{CurrentFrame:N0} / {ActiveSource.FrameCount:N0}";

    public string ActiveSourceQuickStats => ActiveSource is null
        ? ""
        : $"{ActiveSource.ResolutionLabel} · {ActiveSource.VideoCodecName.ToUpperInvariant()} · {AllSegments.Count(s => s.Kind == "stage")} stages · {AllSegments.Count(s => !s.IsConfirmed)} to review";

    public IReadOnlyList<SegmentItem> TimelineSegments =>
        ActiveSource?.Segments ?? (IReadOnlyList<SegmentItem>)Array.Empty<SegmentItem>();

    public MainWindowViewModel()
    {
        _sidecar = new SidecarClient();
        _queueService = new ExportQueueService(_sidecar);
        _player = new LibMpvPlayer();
        _undoRedo = new UndoRedoManager<List<SegmentItem>>(list => list.Select(s => s.DeepClone()).ToList());

        _pythonExecutablePath = _sidecar.Options.PythonExecutable;
        _selectedLanguage = LocalizationService.SupportedLanguages[0];
        _releaseTag = Edition.DefaultReleaseTag;
        _outputDirectory = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.MyVideos), "AutoCut Exports");

        foreach (var preset in NamingEngine.GetPresets(Edition))
            NamingPresets.Add(preset);
        _selectedNamingPreset = NamingPresets.FirstOrDefault();
        _filenameTemplate = _selectedNamingPreset?.Template ?? "";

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

        _queueService.ItemUpdated += item =>
        {
            Dispatcher.UIThread.Post(() =>
            {
                var idx = ExportQueue.IndexOf(item);
                if (idx >= 0)
                    ExportQueue[idx] = item;
                if (!string.IsNullOrWhiteSpace(item.CollagePath))
                    LastCollagePath = item.CollagePath;
                RaiseQueueStatsChanged();
                StatusBanner = $"Queue: {item.DisplayName} -> {item.Status}";
            });
        };
    }

    partial void OnPythonExecutablePathChanged(string value)
    {
        if (!string.IsNullOrWhiteSpace(value))
            _sidecar.Options.PythonExecutable = value.Trim();
    }

    partial void OnLastErrorDetailsChanged(string value) => OnPropertyChanged(nameof(HasLastError));
    partial void OnLastCollagePathChanged(string value) => OnPropertyChanged(nameof(HasLastCollage));

    partial void OnCurrentStageChanged(WorkspaceStage value)
    {
        OnPropertyChanged(nameof(IsSourceStage));
        OnPropertyChanged(nameof(IsCutStage));
        OnPropertyChanged(nameof(IsOutputSetupStage));
        OnPropertyChanged(nameof(IsOutputStage));
        if (value == WorkspaceStage.OutputSetup)
            RefreshFilenamePreviews();
    }

    partial void OnSelectedLanguageChanged(LanguageOption value)
    {
        LocalizationService.Instance.CurrentLanguage = value.Code;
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
    partial void OnOutputDirectoryChanged(string value) => RefreshFilenamePreviews();
    partial void OnSegmentFilterKindChanged(string value) => ApplySegmentFilter();
    partial void OnSegmentSearchQueryChanged(string value) => ApplySegmentFilter();

    partial void OnSelectedVideoCodecChanged(string value)
    {
        OnPropertyChanged(nameof(ResolvedContainerExt));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        RefreshFilenamePreviews();
    }

    partial void OnSelectedAudioCodecChanged(string value) => RefreshFilenamePreviews();

    partial void OnOutputContainerChanged(string value)
    {
        OnPropertyChanged(nameof(ResolvedContainerExt));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        RefreshFilenamePreviews();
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
    }

    partial void OnDeinterlacePreviewChanged(bool value)
    {
        _player.Deinterlace = value;
        _ = RefreshExactFramePreviewAsync(CurrentFrame);
    }

    partial void OnCurrentFrameChanged(int value)
    {
        OnPropertyChanged(nameof(CurrentFrameSummary));
        if (ActiveSource is not null)
        {
            ActiveSource.ViewState.CurrentFrame = value;
            CurrentSeconds = TimelineOperations.FrameToSeconds(value, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
        }
        OnPropertyChanged(nameof(CurrentTimecodeText));
    }

    partial void OnActiveSourceChanged(EventSource? value)
    {
        RebuildSegmentViewModels();
        RebuildAudioStreamsView();
        FilmstripItems.Clear();
        FilmstripTiles.Clear();
        CutLastKeptBitmap = null;
        CutFirstExcludedBitmap = null;
        CurrentFrameBitmap = null;

        if (value is not null)
        {
            CurrentFrame = Math.Clamp(value.ViewState.CurrentFrame, 0, Math.Max(0, value.FrameCount - 1));
            ZoomLevel = Math.Clamp(value.ViewState.ZoomLevel, 1.0, 16.0);
            ActiveSourceBroadcastPrefix = value.BroadcastPrefix ?? "";
            ActiveSourceNoAudio = value.NoAudio;
            if (HasLocalVideoFile)
                _player.LoadFile(value.FilePath);
        }
        else
        {
            CurrentFrame = 0;
            CurrentSeconds = 0;
            ActiveSourceBroadcastPrefix = "";
            ActiveSourceNoAudio = false;
        }

        OnPropertyChanged(nameof(TimelineSegments));
        OnPropertyChanged(nameof(CurrentFrameSummary));
        OnPropertyChanged(nameof(ActiveFrameCount));
        OnPropertyChanged(nameof(ActiveDurationSeconds));
        OnPropertyChanged(nameof(HasLocalVideoFile));
        OnPropertyChanged(nameof(ShouldShowNativeVideoHost));
        OnPropertyChanged(nameof(ShowDemoPreviewCard));
        OnPropertyChanged(nameof(HasFilmstripItems));
        OnPropertyChanged(nameof(ResolvedContainerExt));
        OnPropertyChanged(nameof(ResolvedContainerHint));
        OnPropertyChanged(nameof(ActiveSourceQuickStats));
        RefreshFilenamePreviews();
    }

    partial void OnSelectedSegmentChanged(SegmentRowViewModel? value)
    {
        OnPropertyChanged(nameof(HasSelectedSegment));
        OnPropertyChanged(nameof(SelectedSegmentId));
        if (ActiveSource is not null)
            ActiveSource.ViewState.SelectedSegmentId = value?.Id;
        if (value is not null)
        {
            JumpToFrame(value.StartFrame);
            if (IsLooping)
                _player.SetLoopRange(value.StartSeconds, value.EndSeconds);
        }
    }

    // --- Environment Doctor & Diagnostics ---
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
                EnvWarningBanner = res.Summary;
            }
            else
            {
                HasEnvWarning = false;
                EnvWarningBanner = res.Summary;
            }
        }
        catch (Exception ex)
        {
            HasEnvWarning = true;
            EnvWarningBanner = $"Environment check failed: {ex.Message}";
            EnvFullDetails = ex.ToString();
        }
    }

    [RelayCommand]
    private async Task InstallPythonDepsAsync()
    {
        if (IsInstallingDeps) return;
        IsInstallingDeps = true;
        IsBusy = true;
        StatusBanner = "Installing Python AI & Collage dependencies (numpy, opencv, Pillow, onnxruntime)...";
        try
        {
            var res = await _sidecar.InstallDependenciesAsync();
            if (res.ExitCode == 0)
            {
                StatusBanner = "Dependencies installed successfully! Re-checking environment...";
                LastErrorDetails = "";
                await CheckEnvironmentAsync();
            }
            else
            {
                var summary = SidecarClient.ExtractReadableError(res.StdErr, res.ExitCode);
                LastErrorDetails = $"{res.StdOut}\n{res.StdErr}".Trim();
                StatusBanner = $"Dependency install failed: {summary}";
            }
        }
        catch (Exception ex)
        {
            RecordError("Dependency install failed", ex);
        }
        finally
        {
            IsInstallingDeps = false;
            IsBusy = false;
        }
    }

    [RelayCommand]
    private void SwitchStage(string stageName)
    {
        if (Enum.TryParse<WorkspaceStage>(stageName, true, out var stage))
            CurrentStage = stage;
    }

    [RelayCommand]
    private void ToggleTheme()
    {
        IsDarkTheme = !IsDarkTheme;
        if (Application.Current is not null)
            Application.Current.RequestedThemeVariant = IsDarkTheme ? ThemeVariant.Dark : ThemeVariant.Light;
    }

    [RelayCommand] private void ToggleShortcuts() => ShowShortcutsOverlay = !ShowShortcutsOverlay;
    [RelayCommand] private void ToggleLicenses() => ShowLicensesOverlay = !ShowLicensesOverlay;
    [RelayCommand] private void ToggleDiagnostics() => ShowDiagnosticsOverlay = !ShowDiagnosticsOverlay;

    /// <summary>
    /// Auto-populates EventName, BroadcastDate, BroadcastPrefix, ProgramPreset,
    /// and NamingPreset from filename heuristics + sidecar inferred_metadata.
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

        if (!string.IsNullOrWhiteSpace(prefix) && (forceUpdate || string.IsNullOrWhiteSpace(src.BroadcastPrefix)))
            src.BroadcastPrefix = prefix;

        if (!string.IsNullOrWhiteSpace(date))
            BroadcastDate = date;

        if (!string.IsNullOrWhiteSpace(showName))
        {
            var isPlaceholder = string.IsNullOrWhiteSpace(EventName) ||
                                EventName.StartsWith("Untitled", StringComparison.OrdinalIgnoreCase);
            if (forceUpdate || isPlaceholder || Sources.Count <= 1)
                EventName = showName;
        }

        if (!string.IsNullOrWhiteSpace(preset) && preset != "auto" &&
            (forceUpdate || SelectedProgramPreset == "auto"))
        {
            if (ProgramPresets.Contains(preset))
                SelectedProgramPreset = preset;
        }

        // Auto-pick best matching naming preset
        if (forceUpdate || SelectedNamingPreset is null)
        {
            var matchedPreset = NamingPresets.FirstOrDefault(p => p.Id == namingPresetId);
            if (matchedPreset is not null)
                SelectedNamingPreset = matchedPreset;
        }

        // Auto-pick video mode that preserves source extension on MP4/TS/MOV, or smart-render on MKV
        if (forceUpdate && !string.IsNullOrWhiteSpace(src.FilePath))
        {
            var srcExt = (Path.GetExtension(src.FilePath) ?? "").TrimStart('.').ToLowerInvariant();
            if (srcExt is "mp4" or "mov" or "ts" or "m2ts")
                SelectedVideoCodec = "stream-copy";
            else if (srcExt == "mkv" && src.VideoCodecName.Equals("mpeg2video", StringComparison.OrdinalIgnoreCase))
                SelectedVideoCodec = "mpeg2-smart";
            else if (srcExt == "mkv" && src.VideoCodecName.Equals("hevc", StringComparison.OrdinalIgnoreCase))
                SelectedVideoCodec = "hevc-smart";
        }

        // Fill empty segment Event fields with detected show name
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

    [RelayCommand]
    private void LoadDemoProject()
    {
        var repoRoot = _sidecar.Options.RepositoryRoot;
        var mbPath = Path.Combine(repoRoot, "samples", "music-bank-1315.json");
        var mamaPath = Path.Combine(repoRoot, "samples", "mama-2026-hearts2hearts.json");

        Sources.Clear();
        Project.Sources.Clear();

        if (File.Exists(mbPath))
            LoadSampleManifestIntoSources(mbPath, "KBS2 Music Bank Ep.1315 (Demo)", "Part 1 · Weekly Show", "1080i", "mpeg2video", "tt");
        if (File.Exists(mamaPath))
            LoadSampleManifestIntoSources(mamaPath, "2026 MAMA Awards · Hearts2Hearts Medley (Demo)", "Award Stage · Chapters", "1080p", "h264", "progressive");

        if (Sources.Count == 0)
        {
            var fallback = new EventSource
            {
                DisplayName = "261204 SBS Inkigayo Demo 1080p.mp4",
                FrameCount = 108000,
                DurationSeconds = 3600,
                ResolutionLabel = "1080p",
                VideoCodecName = "hevc",
                BroadcastPrefix = "261204 SBS 인기가요",
                AnalysisStatus = "demo",
                Segments =
                [
                    new SegmentItem { Id = "mc-01", Kind = "mc", Title = "Opening MC", Event = "SBS Inkigayo", StartFrame = 0, EndFrame = 5400, StartSeconds = 0, EndSeconds = 180, State = "confirmed", KindVerified = true, BoundaryVerified = true, IdentityVerified = true },
                    new SegmentItem { Id = "stage-01", Kind = "stage", Artist = "aespa", ArtistAliases = "에스파", Title = "Supernova", Event = "SBS Inkigayo", StartFrame = 5400, EndFrame = 12600, StartSeconds = 180, EndSeconds = 420, State = "needs_review" },
                    new SegmentItem { Id = "stage-02", Kind = "stage", Artist = "IVE", ArtistAliases = "아이브", Title = "HEYA", Event = "SBS Inkigayo", StartFrame = 12600, EndFrame = 19800, StartSeconds = 420, EndSeconds = 660, State = "confirmed", KindVerified = true, BoundaryVerified = true, IdentityVerified = true },
                    new SegmentItem { Id = "award-01", Kind = "award", Artist = "NCT DREAM", Title = "1위 수상", Event = "SBS Inkigayo", Award = "1st Place Trophy", StartFrame = 19800, EndFrame = 25200, StartSeconds = 660, EndSeconds = 840, State = "needs_review" },
                    new SegmentItem { Id = "encore-01", Kind = "encore", Artist = "NCT DREAM", Title = "Boogie Woogie (Encore)", Event = "SBS Inkigayo", StartFrame = 25200, EndFrame = 108000, StartSeconds = 840, EndSeconds = 3600, SourceEndsDuringClip = true, State = "needs_review" }
                ]
            };
            Sources.Add(fallback);
            Project.Sources.Add(fallback);
        }

        // Auto-populate show metadata from the loaded demo source
        var primary = Sources[0];
        if (!string.IsNullOrWhiteSpace(primary.BroadcastPrefix))
        {
            var parts = primary.BroadcastPrefix.Split(' ', 2, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 2 && parts[0].Length == 6 && parts[0].All(char.IsDigit))
            {
                BroadcastDate = parts[0];
                EventName = parts[1];
            }
            else
            {
                EventName = primary.BroadcastPrefix;
            }
        }
        else
        {
            EventName = "KBS2 Music Bank Ep.1315";
        }
        SelectedProgramPreset = "music-bank";

        // Synthesize realistic demo waveform and smart-render preview spans
        var rng = new Random(42);
        WaveformPeaks = Enumerable.Range(0, 600).Select(i => 0.18 + 0.72 * Math.Abs(Math.Sin(i * 0.08)) * (0.5 + 0.5 * rng.NextDouble())).ToArray();
        ActiveRenderRanges =
        [
            new VideoRangeSpan { Action = "encode", StartFrame = 0, EndFrame = 48 },
            new VideoRangeSpan { Action = "copy", StartFrame = 48, EndFrame = 5048 },
            new VideoRangeSpan { Action = "encode", StartFrame = 5048, EndFrame = 5097 }
        ];

        ActiveSource = primary;
        OnPropertyChanged(nameof(HasSources));
        SelectAllStages();
        CurrentStage = WorkspaceStage.Cut;
        StatusBanner = $"Loaded demo project ({EventName} · {BroadcastDate}) — ready to review, edit metadata, and test naming/render plans.";
    }

    private void LoadSampleManifestIntoSources(string manifestPath, string displayName, string partLabel, string res, string codec, string fieldOrder)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var root = doc.RootElement;
        var frameCount = root.GetProperty("frame_count").GetInt32();
        var prefix = root.TryGetProperty("broadcast_prefix", out var bp) ? bp.GetString() ?? "" : "";
        var fps = fieldOrder == "tt" ? 29.97 : 30.0;
        var segments = JsonSerializer.Deserialize(
            root.GetProperty("segments").GetRawText(), AutoCutJsonContext.Default.ListSegmentItem) ?? new();

        foreach (var seg in segments)
        {
            if (seg.EndSeconds <= 0 && seg.EndFrame > 0)
            {
                seg.StartSeconds = Math.Round(seg.StartFrame / fps, 3);
                seg.EndSeconds = Math.Round(seg.EndFrame / fps, 3);
            }
            if (string.IsNullOrWhiteSpace(seg.Event) && !string.IsNullOrWhiteSpace(prefix))
                seg.Event = prefix;
            seg.State = "confirmed";
            seg.KindVerified = true;
            seg.BoundaryVerified = true;
            seg.IdentityVerified = true;
        }

        var src = new EventSource
        {
            DisplayName = displayName,
            FilePath = manifestPath,
            PartLabel = partLabel,
            BroadcastPrefix = prefix,
            FrameCount = frameCount,
            DurationSeconds = Math.Round(frameCount / fps, 2),
            ResolutionLabel = res,
            VideoCodecName = codec,
            FieldOrder = fieldOrder,
            AnalysisStatus = "reviewed-sample",
            Segments = segments,
            AudioStreams =
            [
                new AudioStreamInfo { Index = 1, CodecName = "aac", Channels = 2, SampleRate = "48000", Language = "kor", Title = "Broadcast Stereo", Enabled = true },
                new AudioStreamInfo { Index = 2, CodecName = "ac3", Channels = 6, SampleRate = "48000", Language = "kor", Title = "5.1 Surround", Enabled = false }
            ],
            SelectedAudioStreams = [1]
        };
        Sources.Add(src);
        Project.Sources.Add(src);
    }

    public async Task ImportMediaFileAsync(string filePath)
    {
        if (!File.Exists(filePath))
            return;

        IsBusy = true;
        StatusBanner = $"Inspecting {Path.GetFileName(filePath)}...";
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
            if (root.TryGetProperty("audio", out var audioArr))
            {
                foreach (var a in audioArr.EnumerateArray())
                {
                    audioList.Add(new AudioStreamInfo
                    {
                        Index = a.GetProperty("index").GetInt32(),
                        CodecName = a.TryGetProperty("codec_name", out var cn) ? cn.GetString() ?? "" : "",
                        Channels = a.TryGetProperty("channels", out var ch) ? ch.GetInt32() : 2,
                        SampleRate = a.TryGetProperty("sample_rate", out var sr) ? sr.GetString() ?? "" : "",
                        Language = a.TryGetProperty("language", out var lg) ? lg.GetString() ?? "" : "",
                        Title = a.TryGetProperty("title", out var tt) ? tt.GetString() ?? "" : "",
                        Enabled = true
                    });
                }
            }

            var frameCount = root.GetProperty("frame_count").GetInt32();
            var duration = root.GetProperty("duration").GetDouble();
            var src = new EventSource
            {
                FilePath = filePath,
                DisplayName = Path.GetFileName(filePath),
                WorkspaceDir = workDir,
                SourceFingerprint = root.GetProperty("source_fingerprint").GetString() ?? "",
                SourceSize = new FileInfo(filePath).Length,
                FrameCount = frameCount,
                DurationSeconds = duration,
                FirstPts = root.GetProperty("first_pts").GetInt64(),
                EndPts = root.GetProperty("end_pts").GetInt64(),
                VideoTimeBase = root.GetProperty("time_base").GetString() ?? "1/90000",
                VideoStreamIndex = video.GetProperty("index").GetInt32(),
                VideoCodecName = video.TryGetProperty("codec_name", out var vc) ? vc.GetString() ?? "" : "",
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
            StatusBanner = $"Loaded {src.DisplayName} ({src.ResolutionLabel} {src.VideoCodecName.ToUpperInvariant()}, {src.FrameCount:N0} frames) · Matched: {EventName} ({BroadcastDate}) · Output: {ResolvedContainerExt}";

            _ = LoadSourceVisualsAsync(src);
        }
        catch (Exception ex)
        {
            RecordError("Import failed", ex);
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
            var stripTask = _sidecar.FilmstripAsync(src.FilePath, src.WorkspaceDir, 12, 180, src.VideoStreamIndex);
            var previewTask = RefreshExactFramePreviewAsync(0);
            await Task.WhenAll(wfTask, stripTask, previewTask);

            if (!ReferenceEquals(ActiveSource, src)) return;

            WaveformPeaks = await wfTask;
            var tiles = await stripTask;
            FilmstripTiles.Clear();
            FilmstripItems.Clear();
            foreach (var t in tiles)
            {
                FilmstripTiles.Add(t);
                Bitmap? bmp = null;
                if (!string.IsNullOrWhiteSpace(t.ImageBase64))
                {
                    try
                    {
                        using var ms = new MemoryStream(Convert.FromBase64String(t.ImageBase64));
                        bmp = new Bitmap(ms);
                    }
                    catch { }
                }
                FilmstripItems.Add(new FilmstripItemViewModel
                {
                    Frame = t.Frame,
                    Seconds = t.Seconds,
                    Thumbnail = bmp
                });
            }
            OnPropertyChanged(nameof(HasFilmstripItems));
        }
        catch { /* Non-fatal background visual enrichment */ }
    }

    [RelayCommand]
    private async Task AnalyzeActiveSourceAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile)
        {
            StatusBanner = "Import a local video file first to run AI analysis.";
            return;
        }

        _analysisCts?.Cancel();
        _analysisCts = new CancellationTokenSource();
        IsBusy = true;
        ActiveSource.AnalysisStatus = "analyzing";
        ProgressLog.Clear();
        var evidenceTicks = new List<double>();
        StatusBanner = $"Analyzing {ActiveSource.DisplayName} ({SelectedProgramPreset})...";

        try
        {
            using var det = await _sidecar.AnalyzeAsync(
                ActiveSource.FilePath,
                ActiveSource.WorkspaceDir,
                programPreset: SelectedProgramPreset,
                onProgress: ev => Dispatcher.UIThread.Post(() =>
                {
                    ProgressLog.Add(ev);
                    ActiveTaskPhase = $"{ev.Phase} · {ev.Status} ({ev.RunSeconds:F1}s)";
                    TryCollectEvidenceTicks(ev.RawJson, evidenceTicks);
                    EvidenceTicksSeconds = evidenceTicks.ToArray();
                }),
                videoStream: ActiveSource.VideoStreamIndex,
                ct: _analysisCts.Token);

            using var draftDoc = await _sidecar.DraftAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, false, ActiveSource.VideoStreamIndex, _analysisCts.Token);
            var draftRoot = draftDoc.RootElement;
            var segments = JsonSerializer.Deserialize(
                draftRoot.GetProperty("segments").GetRawText(), AutoCutJsonContext.Default.ListSegmentItem) ?? new();
            var unresolved = JsonSerializer.Deserialize(
                draftRoot.GetProperty("unresolved_candidates").GetRawText(), AutoCutJsonContext.Default.ListDetectionCandidate) ?? new();

            _undoRedo.Record(ActiveSource.Segments);
            ActiveSource.Segments = segments;
            ActiveSource.UnresolvedCandidates = unresolved;

            // Auto-match broadcast prefix, event name, date, and program preset from detection + draft output!
            if (draftRoot.TryGetProperty("broadcast_prefix", out var bpEl) && !string.IsNullOrWhiteSpace(bpEl.GetString()))
                ActiveSource.BroadcastPrefix = bpEl.GetString()!;

            JsonElement? detInferred = det.RootElement.TryGetProperty("inferred_metadata", out var inf) ? inf : null;
            ApplyInferredSourceMetadata(ActiveSource, detInferred, forceUpdate: true);

            ActiveSource.AnalysisStatus = "analyzed";
            RebuildSegmentViewModels();
            SelectAllStages();
            RefreshFilenamePreviews();
            LastErrorDetails = "";
            StatusBanner = $"Analysis complete ({EventName} · {BroadcastDate}): {segments.Count(s => s.Kind == "stage")} stages, {segments.Count(s => s.Kind == "mc")} MCs, {unresolved.Count} unresolved.";
        }
        catch (OperationCanceledException)
        {
            ActiveSource.AnalysisStatus = "cancelled";
            StatusBanner = "Analysis cancelled.";
        }
        catch (Exception ex)
        {
            ActiveSource.AnalysisStatus = "failed";
            RecordError("Analysis error", ex);
        }
        finally
        {
            IsBusy = false;
            ActiveTaskPhase = "";
        }
    }

    [RelayCommand]
    private async Task OneClickAutoCutAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile)
        {
            StatusBanner = "Import a local video file first to run One-Click Auto Cut.";
            return;
        }

        IsBusy = true;
        CurrentStage = WorkspaceStage.Output;
        ProgressLog.Clear();
        Directory.CreateDirectory(OutputDirectory);
        StatusBanner = $"Running One-Click Auto Cut & Collage on {ActiveSource.DisplayName} ({ResolvedContainerExt})...";

        try
        {
            using var result = await _sidecar.AutoExportAsync(
                ActiveSource.FilePath,
                ActiveSource.WorkspaceDir,
                OutputDirectory,
                kinds: ["stage", "award", "encore"],
                programPreset: SelectedProgramPreset,
                codec: SelectedVideoCodec,
                audioCodec: SelectedAudioCodec,
                filenameTemplate: string.IsNullOrWhiteSpace(FilenameTemplate) ? null : FilenameTemplate,
                releaseTag: string.IsNullOrWhiteSpace(ReleaseTag) ? null : ReleaseTag,
                generateCollages: AutoGenerateCollage,
                collageGrid: CollageGrid,
                collageTheme: CollageTheme,
                onProgress: ev => Dispatcher.UIThread.Post(() =>
                {
                    ProgressLog.Add(ev);
                    ActiveTaskPhase = $"{ev.Phase} · {ev.Status} ({ev.RunSeconds:F1}s)";
                }),
                videoStream: ActiveSource.VideoStreamIndex,
                container: OutputContainer);

            var root = result.RootElement;
            var okCount = 0;
            if (root.TryGetProperty("outputs", out var outputs))
            {
                foreach (var o in outputs.EnumerateArray())
                {
                    okCount++;
                    var outPath = o.GetProperty("output").GetString() ?? "";
                    var collagePath = o.TryGetProperty("collage", out var c) ? c.GetString() : null;
                    if (!string.IsNullOrWhiteSpace(collagePath))
                        LastCollagePath = collagePath;
                    ExportQueue.Add(new ExportQueueItem
                    {
                        SourceId = ActiveSource.Id,
                        SourcePath = ActiveSource.FilePath,
                        ClipId = o.GetProperty("id").GetString() ?? "",
                        Kind = o.GetProperty("kind").GetString() ?? "",
                        DisplayName = Path.GetFileName(outPath),
                        OutputPath = outPath,
                        CollagePath = collagePath,
                        DecodedFrames = o.TryGetProperty("decoded_frames", out var df) ? df.GetInt32() : null,
                        Codec = SelectedVideoCodec,
                        AudioCodec = SelectedAudioCodec,
                        Container = OutputContainer,
                        Status = ExportTaskStatus.Completed
                    });
                }
            }
            var failCount = root.TryGetProperty("failed_jobs", out var fj) ? fj.GetArrayLength() : 0;
            var unresolvedCount = root.TryGetProperty("unresolved_candidates", out var uc) ? uc.GetArrayLength() : 0;
            LastErrorDetails = "";
            StatusBanner = $"One-Click finished: {okCount} exported, {failCount} failed, {unresolvedCount} to review.";
        }
        catch (Exception ex)
        {
            RecordError("Auto cut error", ex);
        }
        finally
        {
            IsBusy = false;
            ActiveTaskPhase = "";
        }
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
        StatusBanner = $"Set '{source.DisplayName}' as primary broadcast feed.";
    }

    [RelayCommand]
    private void RemoveSource(EventSource? source)
    {
        if (source is null) return;
        Sources.Remove(source);
        Project.Sources.Remove(source);
        if (ReferenceEquals(ActiveSource, source))
            ActiveSource = Sources.FirstOrDefault();
        OnPropertyChanged(nameof(HasSources));
        StatusBanner = $"Removed source: {source.DisplayName}";
    }

    // --- Playback & Frame-Exact Editing Commands ---
    [RelayCommand] private void TogglePlayPause() => _player.TogglePlayPause();

    [RelayCommand]
    private void StepFrame(string deltaStr)
    {
        if (ActiveSource is null || !int.TryParse(deltaStr, out var delta))
            return;
        _player.Pause();
        JumpToFrame(Math.Clamp(CurrentFrame + delta, 0, Math.Max(0, ActiveSource.FrameCount - 1)));
    }

    [RelayCommand]
    private void StepSeconds(string deltaSecStr)
    {
        if (ActiveSource is null || !double.TryParse(deltaSecStr, CultureInfo.InvariantCulture, out var deltaSec))
            return;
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

    public void JumpToFrame(int frame)
    {
        if (ActiveSource is null)
            return;
        var clamped = Math.Clamp(frame, 0, Math.Max(0, ActiveSource.FrameCount - 1));
        CurrentFrame = clamped;
        var sec = TimelineOperations.FrameToSeconds(clamped, ActiveSource.FrameCount, ActiveSource.DurationSeconds);
        _player.SeekSeconds(sec);
        _ = RefreshExactFramePreviewAsync(clamped);
    }

    public async Task RefreshExactFramePreviewAsync(int frame)
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
            return;
        try
        {
            var res = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, frame, 960, DeinterlacePreview, ActiveSource.VideoStreamIndex);
            if (res is null)
                return;
            using var ms = new MemoryStream(res.Value.PngBytes);
            CurrentFrameBitmap = new Bitmap(ms);
            OnPropertyChanged(nameof(ShowDemoPreviewCard));
        }
        catch { /* ignore preview errors on sample manifests without local video */ }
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
            var kept = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, lastKept, 480, DeinterlacePreview, ActiveSource.VideoStreamIndex);
            var excl = await _sidecar.PreviewFrameAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, firstExcluded, 480, DeinterlacePreview, ActiveSource.VideoStreamIndex);
            if (kept is not null)
            {
                using var ms = new MemoryStream(kept.Value.PngBytes);
                CutLastKeptBitmap = new Bitmap(ms);
            }
            if (excl is not null)
            {
                using var ms = new MemoryStream(excl.Value.PngBytes);
                CutFirstExcludedBitmap = new Bitmap(ms);
            }
            StatusBanner = $"A/B Cut Verify: Last Kept #{lastKept} vs First Excluded #{firstExcluded}";
        }
        catch (Exception ex)
        {
            RecordError("Boundary verify error", ex);
        }
    }

    [RelayCommand]
    private void SetInPoint()
    {
        if (ActiveSource is null || SelectedSegment is null)
            return;
        ApplyTimelineEdit(segs => TimelineOperations.SetSegmentInPoint(segs, SelectedSegment.Id, CurrentFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds));
    }

    [RelayCommand]
    private void SetOutPoint()
    {
        if (ActiveSource is null || SelectedSegment is null)
            return;
        ApplyTimelineEdit(segs => TimelineOperations.SetSegmentOutPoint(segs, SelectedSegment.Id, CurrentFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds));
    }

    [RelayCommand]
    private void SplitAtPlayhead()
    {
        if (ActiveSource is null)
            return;
        ApplyTimelineEdit(segs => TimelineOperations.SplitAtFrame(segs, CurrentFrame, ActiveSource.FrameCount, ActiveSource.DurationSeconds));
    }

    [RelayCommand]
    private void MergeWithNext()
    {
        if (ActiveSource is null || SelectedSegment is null)
            return;
        ApplyTimelineEdit(segs => TimelineOperations.MergeWithNext(segs, SelectedSegment.Id));
    }

    // --- Complete PRD Metadata, Chapters, Roles, Custom Container Tags ---
    [RelayCommand]
    private void AddChapterToSelected()
    {
        if (ActiveSource is null || SelectedSegment is null)
            return;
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
        if (SelectedSegment is null || chapter is null)
            return;
        SelectedSegment.Chapters.Remove(chapter);
        SelectedSegment.SyncBackToModel();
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
        if (SelectedSegment is null || string.IsNullOrWhiteSpace(NewRoleName))
            return;
        SelectedSegment.Roles.Add(new ParticipantRole { Name = NewRoleName.Trim(), Role = NewRoleType });
        SelectedSegment.SyncBackToModel();
        NewRoleName = "";
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void RemoveParticipantRole(ParticipantRole? role)
    {
        if (SelectedSegment is null || role is null)
            return;
        SelectedSegment.Roles.Remove(role);
        SelectedSegment.SyncBackToModel();
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void AddCustomMetadataTag()
    {
        if (SelectedSegment is null || string.IsNullOrWhiteSpace(NewTagKey) || string.IsNullOrWhiteSpace(NewTagValue))
            return;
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
        if (SelectedSegment is null || tag is null)
            return;
        SelectedSegment.CustomMetadataEntries.Remove(tag);
        SelectedSegment.SyncBackToModel();
        AutoSaveProjectSafe();
    }

    [RelayCommand]
    private void ApplyEventMetadataToAllSegments()
    {
        if (ActiveSource is null || AllSegments.Count == 0)
            return;
        foreach (var row in AllSegments)
        {
            row.EventName = EventName;
            row.SyncBackToModel();
        }
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
        StatusBanner = $"Applied event metadata '{EventName}' to all {AllSegments.Count} segments.";
    }

    [RelayCommand]
    private void ConfirmSelectedSegment()
    {
        if (SelectedSegment is null)
            return;
        SelectedSegment.KindVerified = true;
        SelectedSegment.BoundaryVerified = true;
        SelectedSegment.IdentityVerified = true;
        SelectedSegment.State = "confirmed";
        SelectedSegment.SyncBackToModel();
        OnPropertyChanged(nameof(ActiveSourceQuickStats));
        AutoSaveProjectSafe();
        StatusBanner = $"Confirmed & locked manual edits for {SelectedSegment.DisplayTitle}.";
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
        var prev = _undoRedo.Undo(ActiveSource.Segments);
        if (prev is null) return;
        ActiveSource.Segments = prev;
        RebuildSegmentViewModels();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
    }

    [RelayCommand]
    private void Redo()
    {
        if (ActiveSource is null) return;
        var next = _undoRedo.Redo(ActiveSource.Segments);
        if (next is null) return;
        ActiveSource.Segments = next;
        RebuildSegmentViewModels();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
    }

    // --- Audio Track Manager (PRD: Select, Reorder, Language, Title, No-Audio) ---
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
        if (ActiveSource is null) return;
        foreach (var track in ActiveSource.AudioStreams)
            ActiveAudioStreams.Add(track);
    }

    // --- Selection, Output Setup, Render Analyzer & Queue ---
    [RelayCommand]
    private void SelectAllStages()
    {
        if (ActiveSource is null) return;
        var ids = TimelineOperations.SelectAllStagesIds(ActiveSource.Segments, true, ExcludeTruncatedEncore).ToHashSet();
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
    private void SelectNone()
    {
        foreach (var row in AllSegments)
            row.IsSelectedForExport = false;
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
            PreflightSummary = "Select at least one segment or chapter to preflight.";
            return;
        }

        RefreshFilenamePreviews();
        if (!HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            PreflightSummary = $"Client preview ready for {selected.Count} items ({ResolvedContainerHint}) — link local media file for live FFmpeg preflight.";
            return;
        }

        IsBusy = true;
        try
        {
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            var kinds = selected.Select(s => s.Kind).Distinct().ToList();
            var ids = selected.Select(s => s.Id).ToList();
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
            PreflightSummary = $"Preflight OK: {jobs.Count} jobs verified ({SelectedVideoCodec} + {SelectedAudioCodec} -> {ResolvedContainerExt}).";
        }
        catch (Exception ex)
        {
            RecordError("Preflight failed", ex);
            PreflightSummary = $"Preflight failed: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    [RelayCommand]
    private async Task EnqueueAndStartExportAsync()
    {
        if (ActiveSource is null) return;
        SyncAudioTracksToSource();
        var selected = AllSegments.Where(s => s.IsSelectedForExport).ToList();
        if (selected.Count == 0)
        {
            StatusBanner = "Select at least one segment before exporting.";
            return;
        }

        Directory.CreateDirectory(OutputDirectory);
        foreach (var row in selected)
        {
            row.SyncBackToModel();
            var (fname, _) = NamingEngine.Render(
                ActiveSource, row.Model, SelectedVideoCodec, SelectedAudioCodec,
                FilenameTemplate, BroadcastDate, ReleaseTag, EventName, OutputContainer);
            ExportQueue.Add(new ExportQueueItem
            {
                SourceId = ActiveSource.Id,
                SourcePath = ActiveSource.FilePath,
                SourceFingerprint = ActiveSource.SourceFingerprint,
                WorkspaceDir = ActiveSource.WorkspaceDir,
                ClipId = row.Id,
                Kind = row.Kind,
                Unit = ExportUnit,
                DisplayName = row.DisplayTitle,
                OutputPath = Path.Combine(OutputDirectory, fname),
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
        }

        Project.ExportQueue = ExportQueue.ToList();
        CurrentStage = WorkspaceStage.Output;
        await StartExportQueueAsync();
    }

    [RelayCommand]
    private async Task StartExportQueueAsync()
    {
        await _queueService.RunPendingAsync(Project, ExportQueue.ToList(), AutoSaveProjectSafe);
    }

    [RelayCommand]
    private void CancelExportQueue() => _queueService.CancelCurrentRun();

    [RelayCommand]
    private async Task RetryFailedJobsAsync()
    {
        var failed = ExportQueue.Where(j => j.Status == ExportTaskStatus.Failed).ToList();
        foreach (var job in failed)
            await _queueService.RetryItemAsync(Project, job, AutoSaveProjectSafe);
    }

    [RelayCommand]
    private async Task RetrySingleQueueItemAsync(ExportQueueItem? item)
    {
        if (item is null) return;
        await _queueService.RetryItemAsync(Project, item, AutoSaveProjectSafe);
    }

    // --- Additional Studio Features: Collage, Metadata Sidecars, Setlist, Reference, Internal Trainer ---
    [RelayCommand]
    private async Task GenerateQuickCollageAsync()
    {
        if (ActiveSource is null || !HasLocalVideoFile)
        {
            StatusBanner = "Import a local video file to generate a studio contact-sheet collage.";
            return;
        }
        IsBusy = true;
        try
        {
            Directory.CreateDirectory(OutputDirectory);
            var outPath = Path.Combine(OutputDirectory, $"{Path.GetFileNameWithoutExtension(ActiveSource.FilePath)}.collage.jpg");
            var settings = new CollageSettings
            {
                Grid = CollageGrid,
                Theme = CollageTheme,
                TileWidth = CollageTileWidth,
                ShowTimestamps = true,
                ShowHeader = true
            };
            using var doc = await _sidecar.GenerateCollageAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, outPath, settings,
                title: SelectedSegment?.Title ?? ActiveSource.DisplayName,
                artist: SelectedSegment?.Artist,
                subtitle: EventName);
            LastCollagePath = doc.RootElement.GetProperty("output").GetString() ?? outPath;
            StatusBanner = $"Collage generated: {Path.GetFileName(LastCollagePath)}";
        }
        catch (Exception ex)
        {
            RecordError("Collage failed", ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    [RelayCommand]
    private async Task ExportMetadataSidecarAsync(string format)
    {
        if (ActiveSource is null || !HasLocalVideoFile || string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
        {
            StatusBanner = "Link a local video file to export metadata sidecars.";
            return;
        }
        try
        {
            Directory.CreateDirectory(OutputDirectory);
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            var ext = format switch { "chapters-xml" => ".chapters.xml", "edl" => ".edl", _ => ".csv" };
            var dest = Path.Combine(OutputDirectory, $"{Path.GetFileNameWithoutExtension(ActiveSource.FilePath)}{ext}");
            await _sidecar.ExportMetadataSidecarAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, dest, format);
            StatusBanner = $"Exported {format.ToUpperInvariant()} -> {Path.GetFileName(dest)}";
        }
        catch (Exception ex)
        {
            RecordError("Metadata export error", ex);
        }
    }

    public async Task ImportSetlistCsvAsync(string csvPath)
    {
        if (ActiveSource is null || !File.Exists(csvPath))
            return;
        try
        {
            if (HasLocalVideoFile && !string.IsNullOrWhiteSpace(ActiveSource.WorkspaceDir))
            {
                var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                    ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                    ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
                using var doc = await _sidecar.ReconcileSetlistAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, csvPath);
                var r = doc.RootElement;
                var matchedCount = r.GetProperty("matched_count").GetInt32();
                var missingCount = r.GetProperty("missing_count").GetInt32();
                var extraCount = r.GetProperty("extra_count").GetInt32();

                SetlistEntries.Clear();
                if (r.TryGetProperty("matched", out var mArr))
                {
                    foreach (var m in mArr.EnumerateArray())
                    {
                        SetlistEntries.Add(new SetlistEntry
                        {
                            Order = SetlistEntries.Count + 1,
                            Artist = m.TryGetProperty("artist", out var a) ? a.GetString() ?? "" : "",
                            Title = m.TryGetProperty("title", out var t) ? t.GetString() ?? "" : "",
                            Kind = "stage",
                            MatchedSegmentId = m.TryGetProperty("segment_id", out var sid) ? sid.GetString() : null,
                            MatchStatus = "matched"
                        });
                    }
                }
                if (r.TryGetProperty("missing", out var missArr))
                {
                    foreach (var m in missArr.EnumerateArray())
                    {
                        SetlistEntries.Add(new SetlistEntry
                        {
                            Order = SetlistEntries.Count + 1,
                            Artist = m.TryGetProperty("artist", out var a) ? a.GetString() ?? "" : "",
                            Title = m.TryGetProperty("title", out var t) ? t.GetString() ?? "" : "",
                            Kind = "stage",
                            MatchStatus = "missing"
                        });
                    }
                }
                if (r.TryGetProperty("extra", out var extArr))
                {
                    foreach (var m in extArr.EnumerateArray())
                    {
                        SetlistEntries.Add(new SetlistEntry
                        {
                            Order = SetlistEntries.Count + 1,
                            Artist = m.TryGetProperty("artist", out var a) ? a.GetString() ?? "" : "",
                            Title = m.TryGetProperty("title", out var t) ? t.GetString() ?? "" : "",
                            Kind = "stage",
                            MatchedSegmentId = m.TryGetProperty("segment_id", out var sid) ? sid.GetString() : null,
                            MatchStatus = "extra"
                        });
                    }
                }

                SetlistSummary = $"Matched: {matchedCount} · Missing: {missingCount} · Extra: {extraCount}";
                StatusBanner = $"Setlist reconciled — {SetlistSummary}";
            }
            else
            {
                // Local CSV reconciliation even in Demo/offline mode
                var lines = await File.ReadAllLinesAsync(csvPath);
                SetlistEntries.Clear();
                var matched = 0;
                var missing = 0;
                foreach (var line in lines.Skip(1))
                {
                    var cols = line.Split(',');
                    if (cols.Length < 2) continue;
                    var artist = cols[0].Trim().Trim('"');
                    var title = cols[1].Trim().Trim('"');
                    var seg = AllSegments.FirstOrDefault(s =>
                        s.Artist.Contains(artist, StringComparison.OrdinalIgnoreCase) &&
                        s.Title.Contains(title, StringComparison.OrdinalIgnoreCase));
                    if (seg is not null) matched++; else missing++;
                    SetlistEntries.Add(new SetlistEntry
                    {
                        Order = SetlistEntries.Count + 1,
                        Artist = artist,
                        Title = title,
                        Kind = "stage",
                        MatchedSegmentId = seg?.Id,
                        MatchStatus = seg is not null ? "matched" : "missing"
                    });
                }
                SetlistSummary = $"Matched: {matched} · Missing: {missing}";
                StatusBanner = $"Setlist checked — {SetlistSummary}";
            }
        }
        catch (Exception ex)
        {
            RecordError("Setlist import error", ex);
        }
    }

    [RelayCommand]
    private async Task SaveSelectedAudioReferenceAsync()
    {
        if (ActiveSource is null || SelectedSegment is null || !HasLocalVideoFile)
            return;
        try
        {
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                ActiveSource.FilePath, ActiveSource.WorkspaceDir, ActiveSource.Segments,
                ActiveSource.BroadcastPrefix, ActiveSource.VideoStreamIndex);
            var refDir = Path.Combine(OutputDirectory, $"ref-{SelectedSegment.Id}-{DateTime.UtcNow:HHmmss}");
            await _sidecar.SaveAudioReferenceAsync(ActiveSource.FilePath, ActiveSource.WorkspaceDir, reviewedPath, SelectedSegment.Id, refDir);
            StatusBanner = $"Saved reusable audio reference -> {refDir}";
        }
        catch (Exception ex)
        {
            RecordError("Reference save error", ex);
        }
    }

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
            StatusBanner = $"[INTERNAL] Exported {count} labeled frames to {targetDir}";
        }
        catch (Exception ex)
        {
            RecordError("Dataset export error", ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    public void SaveProjectTo(string path)
    {
        SyncAudioTracksToSource();
        foreach (var row in AllSegments)
            row.SyncBackToModel();

        _projectFilePath = path;
        Project.EventName = EventName;
        Project.BroadcastDate = BroadcastDate;
        Project.ProgramPreset = SelectedProgramPreset;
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
        ProjectStorage.Save(Project, path);
        StatusBanner = $"Saved project -> {Path.GetFileName(path)}";
    }

    public void OpenProjectFrom(string path)
    {
        var loaded = ProjectStorage.Load(path);
        _projectFilePath = path;
        Project = loaded;
        EventName = loaded.EventName;
        BroadcastDate = loaded.BroadcastDate;
        SelectedProgramPreset = loaded.ProgramPreset;
        OutputDirectory = loaded.OutputDirectory;
        OutputContainer = string.IsNullOrWhiteSpace(loaded.OutputContainer) ? "auto" : loaded.OutputContainer;
        FilenameTemplate = loaded.FilenameTemplate;
        ReleaseTag = loaded.ReleaseTag;
        SelectedVideoCodec = loaded.VideoCodec;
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
            ExportQueue.Add(q);

        ActiveSource = Sources.FirstOrDefault(s => s.Id == loaded.ActiveSourceId) ?? Sources.FirstOrDefault();
        OnPropertyChanged(nameof(HasSources));
        StatusBanner = $"Opened project: {Path.GetFileName(path)}";
    }

    public void SelectSegmentById(string id)
    {
        var found = AllSegments.FirstOrDefault(s => s.Id == id);
        if (found is not null)
            SelectedSegment = found;
    }

    private void RecordError(string prefix, Exception ex)
    {
        StatusBanner = $"{prefix}: {ex.Message}";
        LastErrorDetails = ex is SidecarException se
            ? $"{prefix} (exit {se.ExitCode}):\n{se.Message}\n\n--- Full Sidecar Output ---\n{se.FullDetails}"
            : $"{prefix}:\n{ex}";
    }

    private void RaiseQueueStatsChanged()
    {
        OnPropertyChanged(nameof(CompletedQueueCount));
        OnPropertyChanged(nameof(FailedQueueCount));
        OnPropertyChanged(nameof(PendingQueueCount));
        OnPropertyChanged(nameof(CollageQueueCount));
    }

    private void ApplyTimelineEdit(Func<IReadOnlyList<SegmentItem>, List<SegmentItem>> mutator)
    {
        if (ActiveSource is null) return;
        _undoRedo.Record(ActiveSource.Segments);
        ActiveSource.Segments = mutator(ActiveSource.Segments);
        RebuildSegmentViewModels();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(TimelineSegments));
        RefreshFilenamePreviews();
        AutoSaveProjectSafe();
    }

    private void RebuildSegmentViewModels()
    {
        var selectedIds = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Id).ToHashSet();
        var prevSelectedId = SelectedSegment?.Id;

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
                    }
                };
                AllSegments.Add(vm);
            }
        }

        ApplySegmentFilter();
        SelectedSegment = AllSegments.FirstOrDefault(s => s.Id == prevSelectedId) ?? AllSegments.FirstOrDefault();
        SyncSelectionCounts();
        OnPropertyChanged(nameof(ActiveSourceQuickStats));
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
            if (kindOk && queryOk)
                FilteredSegments.Add(row);
        }
        SyncSelectionCounts();
    }

    private void SyncSelectionCounts()
    {
        var total = AllSegments.Count(s => s.IsSelectedForExport);
        var visible = FilteredSegments.Count(s => s.IsSelectedForExport);
        TotalSelectedExportCount = total;
        HiddenSelectedExportCount = Math.Max(0, total - visible);
        if (ActiveSource is not null)
            ActiveSource.SelectedClipIds = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Id).ToList();
    }

    private void RefreshFilenamePreviews()
    {
        FilenamePreviews.Clear();
        if (ActiveSource is null)
            return;
        var selected = AllSegments.Where(s => s.IsSelectedForExport).Select(s => s.Model).ToList();
        var previews = NamingEngine.PreviewBatch(
            ActiveSource, selected, SelectedVideoCodec, SelectedAudioCodec,
            FilenameTemplate, OutputDirectory, BroadcastDate, ReleaseTag, EventName, OutputContainer);
        foreach (var item in previews)
            FilenamePreviews.Add(item);
    }

    private void AutoSaveProjectSafe()
    {
        if (!string.IsNullOrWhiteSpace(_projectFilePath))
        {
            try { SaveProjectTo(_projectFilePath); } catch { }
        }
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
        if (string.IsNullOrWhiteSpace(OutputDirectory)) return;
        Directory.CreateDirectory(OutputDirectory);
        OpenPathInOs(OutputDirectory);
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

    public void Dispose()
    {
        _analysisCts?.Cancel();
        _queueService.CancelCurrentRun();
        _player.Dispose();
    }
}
