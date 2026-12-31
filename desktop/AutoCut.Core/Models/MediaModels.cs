using System.ComponentModel;
using System.Text.Json.Serialization;

namespace AutoCut.Core.Models;

public enum WorkspaceStage
{
    Source = 0,
    Cut = 1,
    OutputSetup = 2,
    Output = 3
}

public enum ExportTaskStatus
{
    Queued,
    Running,
    Completed,
    PartiallyCompleted,
    Failed,
    Cancelled,
    Interrupted
}

public sealed class ProjectDocument
{
    [JsonPropertyName("schemaVersion")]
    public int SchemaVersion { get; set; } = 1;

    [JsonPropertyName("projectId")]
    public string ProjectId { get; set; } = Guid.NewGuid().ToString("N");

    [JsonPropertyName("eventName")]
    public string EventName { get; set; } = "Untitled Event";

    [JsonPropertyName("broadcastDate")]
    public string BroadcastDate { get; set; } = "";

    [JsonPropertyName("programPreset")]
    public string ProgramPreset { get; set; } = "auto";

    [JsonPropertyName("outputDirectory")]
    public string OutputDirectory { get; set; } = "";

    [JsonPropertyName("namingPresetId")]
    public string NamingPresetId { get; set; } = "broadcast";

    [JsonPropertyName("filenameTemplate")]
    public string FilenameTemplate { get; set; } = "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}";

    [JsonPropertyName("releaseTag")]
    public string ReleaseTag { get; set; } = "";

    [JsonPropertyName("videoCodec")]
    public string VideoCodec { get; set; } = "hevc-smart";

    [JsonPropertyName("outputContainer")]
    public string OutputContainer { get; set; } = "auto";

    [JsonPropertyName("audioCodec")]
    public string AudioCodec { get; set; } = "aac";

    [JsonPropertyName("collage")]
    public CollageSettings Collage { get; set; } = new();

    [JsonPropertyName("sources")]
    public List<EventSource> Sources { get; set; } = new();

    [JsonPropertyName("activeSourceId")]
    public string? ActiveSourceId { get; set; }

    [JsonPropertyName("setlist")]
    public List<SetlistEntry> Setlist { get; set; } = new();

    [JsonPropertyName("exportQueue")]
    public List<ExportQueueItem> ExportQueue { get; set; } = new();

    [JsonPropertyName("updatedAtUtc")]
    public DateTime UpdatedAtUtc { get; set; } = DateTime.UtcNow;
}

public sealed class EventSource
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = Guid.NewGuid().ToString("N")[..10];

    [JsonPropertyName("filePath")]
    public string FilePath { get; set; } = "";

    [JsonPropertyName("displayName")]
    public string DisplayName { get; set; } = "";

    [JsonPropertyName("partLabel")]
    public string PartLabel { get; set; } = "Main";

    [JsonPropertyName("feedLabel")]
    public string FeedLabel { get; set; } = "Primary";

    [JsonPropertyName("isPrimaryFeed")]
    public bool IsPrimaryFeed { get; set; } = true;

    [JsonPropertyName("workspaceDir")]
    public string WorkspaceDir { get; set; } = "";

    [JsonPropertyName("broadcastPrefix")]
    public string BroadcastPrefix { get; set; } = "";

    [JsonPropertyName("sourceFingerprint")]
    public string SourceFingerprint { get; set; } = "";

    [JsonPropertyName("sourceSize")]
    public long SourceSize { get; set; }

    [JsonPropertyName("frameCount")]
    public int FrameCount { get; set; }

    [JsonPropertyName("durationSeconds")]
    public double DurationSeconds { get; set; }

    [JsonPropertyName("firstPts")]
    public long FirstPts { get; set; }

    [JsonPropertyName("endPts")]
    public long EndPts { get; set; }

    [JsonPropertyName("videoTimeBase")]
    public string VideoTimeBase { get; set; } = "1/90000";

    [JsonPropertyName("videoStreamIndex")]
    public int VideoStreamIndex { get; set; }

    [JsonPropertyName("resolutionLabel")]
    public string ResolutionLabel { get; set; } = "";

    [JsonPropertyName("videoCodecName")]
    public string VideoCodecName { get; set; } = "";

    [JsonPropertyName("videoFps")]
    public double VideoFps { get; set; }

    [JsonPropertyName("videoBitrateKbps")]
    public int VideoBitrateKbps { get; set; }

    [JsonPropertyName("audioBitrateKbps")]
    public int AudioBitrateKbps { get; set; }

    [JsonPropertyName("fieldOrder")]
    public string FieldOrder { get; set; } = "progressive";

    [JsonPropertyName("audioStreams")]
    public List<AudioStreamInfo> AudioStreams { get; set; } = new();

    [JsonPropertyName("selectedAudioStreams")]
    public List<int> SelectedAudioStreams { get; set; } = new();

    [JsonPropertyName("noAudio")]
    public bool NoAudio { get; set; }

    [JsonPropertyName("analysisStatus")]
    public string AnalysisStatus { get; set; } = "idle";

    [JsonPropertyName("segments")]
    public List<SegmentItem> Segments { get; set; } = new();

    [JsonPropertyName("unresolvedCandidates")]
    public List<DetectionCandidate> UnresolvedCandidates { get; set; } = new();

    [JsonPropertyName("selectedClipIds")]
    public List<string> SelectedClipIds { get; set; } = new();

    [JsonPropertyName("viewState")]
    public SourceViewState ViewState { get; set; } = new();

    [JsonPropertyName("recordXServerUrl")]
    public string RecordXServerUrl { get; set; } = "";

    [JsonPropertyName("recordXNode")]
    public string RecordXNode { get; set; } = "";

    [JsonPropertyName("recordXJobId")]
    public string RecordXJobId { get; set; } = "";

    [JsonPropertyName("recordXState")]
    public string RecordXState { get; set; } = "";

    [JsonPropertyName("isLiveRecordingSource")]
    public bool IsLiveRecordingSource { get; set; }

    public bool IsInterlaced => FieldOrder is "tt" or "bb" or "tb" or "bt";
}

public sealed record RecordXLiveJobItem(
    string Id,
    string Node,
    string Title,
    string ChannelName,
    string State,
    bool IsActive,
    bool Broadcast,
    string Ext,
    long SizeBytes,
    double CapturedSeconds,
    bool HasFile)
{
    public string DisplayNodeLabel => string.Equals(Node, "local", StringComparison.OrdinalIgnoreCase) ? "Mac" : Node;
    public string DisplaySubtitle
    {
        get
        {
            var mb = SizeBytes / (1024.0 * 1024.0);
            var tag = IsActive ? "LIVE" : State.ToUpperInvariant();
            return $"{DisplayNodeLabel} · {ChannelName} · {tag} · {mb:F1} MB";
        }
    }
}

public sealed class SourceViewState
{
    [JsonPropertyName("currentFrame")]
    public int CurrentFrame { get; set; }

    [JsonPropertyName("zoomLevel")]
    public double ZoomLevel { get; set; } = 1.0;

    [JsonPropertyName("selectedSegmentId")]
    public string? SelectedSegmentId { get; set; }

    [JsonPropertyName("exportUnit")]
    public string ExportUnit { get; set; } = "segment";
}

public sealed class AudioStreamInfo : INotifyPropertyChanged
{
    private bool _enabled = true;

    public event PropertyChangedEventHandler? PropertyChanged;

    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("codec_name")]
    public string CodecName { get; set; } = "";

    [JsonPropertyName("channels")]
    public int Channels { get; set; }

    [JsonPropertyName("sample_rate")]
    public string SampleRate { get; set; } = "";

    [JsonPropertyName("language")]
    public string Language { get; set; } = "und";

    [JsonPropertyName("title")]
    public string Title { get; set; } = "";

    [JsonPropertyName("bitrateKbps")]
    public int BitrateKbps { get; set; }

    [JsonPropertyName("enabled")]
    public bool Enabled
    {
        get => _enabled;
        set
        {
            if (_enabled == value) return;
            _enabled = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(Enabled)));
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(DisplayLabel)));
        }
    }

    [JsonIgnore]
    public string DisplayLabel
    {
        get
        {
            var codec = string.IsNullOrWhiteSpace(CodecName) ? "AUDIO" : CodecName.ToUpperInvariant();
            var ch = Channels > 0 ? $" {Channels}ch" : "";
            var lang = !string.IsNullOrWhiteSpace(Language) && !Language.Equals("und", StringComparison.OrdinalIgnoreCase)
                ? $" {Language}"
                : "";
            var br = BitrateKbps > 0 ? $" ({BitrateKbps}k)" : "";
            var title = !string.IsNullOrWhiteSpace(Title) ? $" · {Title.Trim()}" : "";
            return $"#{Index} {codec}{ch}{lang}{br}{title}";
        }
    }
}

public sealed class ParticipantRole
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("role")]
    public string Role { get; set; } = "performer"; // performer, winner, presenter, mc, cameo, mentioned
}

public sealed class ChapterItem
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("parent_id")]
    public string ParentId { get; set; } = "";

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "song";

    [JsonPropertyName("title")]
    public string Title { get; set; } = "";

    [JsonPropertyName("artist")]
    public string? Artist { get; set; }

    [JsonPropertyName("filename_label")]
    public string? FilenameLabel { get; set; }

    [JsonPropertyName("start_frame")]
    public int StartFrame { get; set; }

    [JsonPropertyName("end_frame")]
    public int EndFrame { get; set; }

    [JsonPropertyName("start_seconds")]
    public double StartSeconds { get; set; }

    [JsonPropertyName("end_seconds")]
    public double EndSeconds { get; set; }

    [JsonPropertyName("notes")]
    public string? Notes { get; set; }

    public ChapterItem DeepClone() => new()
    {
        Id = Id,
        ParentId = ParentId,
        Kind = Kind,
        Title = Title,
        Artist = Artist,
        FilenameLabel = FilenameLabel,
        StartFrame = StartFrame,
        EndFrame = EndFrame,
        StartSeconds = StartSeconds,
        EndSeconds = EndSeconds,
        Notes = Notes
    };
}

public sealed class SegmentItem
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "unclassified";

    [JsonPropertyName("artist")]
    public string? Artist { get; set; }

    [JsonPropertyName("title")]
    public string? Title { get; set; }

    [JsonPropertyName("filename_label")]
    public string? FilenameLabel { get; set; }

    [JsonPropertyName("event")]
    public string? Event { get; set; }

    [JsonPropertyName("award")]
    public string? Award { get; set; }

    [JsonPropertyName("episode")]
    public string? Episode { get; set; }

    [JsonPropertyName("notes")]
    public string? Notes { get; set; }

    [JsonPropertyName("start_note")]
    public string? StartNote { get; set; }

    [JsonPropertyName("end_note")]
    public string? EndNote { get; set; }

    [JsonPropertyName("artist_aliases")]
    public string? ArtistAliases { get; set; }

    [JsonPropertyName("kind_verified")]
    public bool KindVerified { get; set; }

    [JsonPropertyName("boundary_verified")]
    public bool BoundaryVerified { get; set; }

    [JsonPropertyName("identity_verified")]
    public bool IdentityVerified { get; set; }

    [JsonPropertyName("pad_before_seconds")]
    public double PadBeforeSeconds { get; set; }

    [JsonPropertyName("pad_after_seconds")]
    public double PadAfterSeconds { get; set; }

    [JsonPropertyName("state")]
    public string State { get; set; } = "needs_review"; // needs_review, confirmed, automatically_selected

    [JsonPropertyName("start_frame")]
    public int StartFrame { get; set; }

    [JsonPropertyName("end_frame")]
    public int EndFrame { get; set; }

    [JsonPropertyName("start_seconds")]
    public double StartSeconds { get; set; }

    [JsonPropertyName("end_seconds")]
    public double EndSeconds { get; set; }

    [JsonPropertyName("source_ends_during_clip")]
    public bool SourceEndsDuringClip { get; set; }

    [JsonPropertyName("related_stage_id")]
    public string? RelatedStageId { get; set; }

    [JsonPropertyName("performance_reference_id")]
    public string? PerformanceReferenceId { get; set; }

    [JsonPropertyName("include_adjacent_intro")]
    public bool IncludeAdjacentIntro { get; set; }

    [JsonPropertyName("manual_locked_fields")]
    public List<string> ManualLockedFields { get; set; } = new();

    [JsonPropertyName("roles")]
    public List<ParticipantRole> Roles { get; set; } = new();

    [JsonPropertyName("custom_metadata")]
    public Dictionary<string, string> CustomMetadata { get; set; } = new();

    [JsonPropertyName("chapters")]
    public List<ChapterItem> Chapters { get; set; } = new();

    [JsonIgnore]
    public double DurationSeconds => Math.Max(0, EndSeconds - StartSeconds);

    [JsonIgnore]
    public int FrameLength => Math.Max(0, EndFrame - StartFrame);

    [JsonIgnore]
    internal string NamingLabel
    {
        get
        {
            if (!string.IsNullOrWhiteSpace(FilenameLabel))
                return FilenameLabel.Trim();

            var label = string.IsNullOrWhiteSpace(Title) ? Id : Title.Trim();
            var artist = Artist?.Trim();
            if (string.IsNullOrEmpty(artist))
                return label;

            var prefix = $"{artist} - ";
            if (label.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                return label[prefix.Length..].Trim();

            foreach (var separator in new[] { " - ", " " })
            {
                var suffix = separator + artist;
                if (label.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
                    return label[..^suffix.Length].Trim();
            }
            return label;
        }
    }

    [JsonIgnore]
    public string DisplayTitle => string.IsNullOrWhiteSpace(Artist)
        ? NamingLabel
        : $"{Artist.Trim()} - {NamingLabel}";

    public SegmentItem DeepClone() => new()
    {
        Id = Id,
        Kind = Kind,
        Artist = Artist,
        Title = Title,
        FilenameLabel = FilenameLabel,
        Event = Event,
        Award = Award,
        Episode = Episode,
        Notes = Notes,
        StartNote = StartNote,
        EndNote = EndNote,
        ArtistAliases = ArtistAliases,
        KindVerified = KindVerified,
        BoundaryVerified = BoundaryVerified,
        IdentityVerified = IdentityVerified,
        PadBeforeSeconds = PadBeforeSeconds,
        PadAfterSeconds = PadAfterSeconds,
        State = State,
        StartFrame = StartFrame,
        EndFrame = EndFrame,
        StartSeconds = StartSeconds,
        EndSeconds = EndSeconds,
        SourceEndsDuringClip = SourceEndsDuringClip,
        RelatedStageId = RelatedStageId,
        PerformanceReferenceId = PerformanceReferenceId,
        IncludeAdjacentIntro = IncludeAdjacentIntro,
        ManualLockedFields = new List<string>(ManualLockedFields),
        Roles = Roles.Select(r => new ParticipantRole { Name = r.Name, Role = r.Role }).ToList(),
        CustomMetadata = new Dictionary<string, string>(CustomMetadata),
        Chapters = Chapters.Select(c => c.DeepClone()).ToList()
    };
}

public sealed class DetectionCandidate
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "";

    [JsonPropertyName("artist")]
    public string? Artist { get; set; }

    [JsonPropertyName("title")]
    public string? Title { get; set; }

    [JsonPropertyName("suggested_start_frame")]
    public int? SuggestedStartFrame { get; set; }

    [JsonPropertyName("suggested_end_frame")]
    public int? SuggestedEndFrame { get; set; }

    [JsonPropertyName("review_issue")]
    public string? ReviewIssue { get; set; }
}

public sealed class CollageSettings
{
    [JsonPropertyName("autoGenerateAfterExport")]
    public bool AutoGenerateAfterExport { get; set; } = true;

    [JsonPropertyName("grid")]
    public string Grid { get; set; } = "4x4";

    [JsonPropertyName("theme")]
    public string Theme { get; set; } = "studio-dark";

    [JsonPropertyName("tileWidth")]
    public int TileWidth { get; set; } = 420;

    [JsonPropertyName("showTimestamps")]
    public bool ShowTimestamps { get; set; } = true;

    [JsonPropertyName("showHeader")]
    public bool ShowHeader { get; set; } = true;
}

public sealed class VideoRangeSpan
{
    [JsonPropertyName("action")]
    public string Action { get; set; } = "encode"; // encode | copy

    [JsonPropertyName("start_frame")]
    public int StartFrame { get; set; }

    [JsonPropertyName("end_frame")]
    public int EndFrame { get; set; }

    [JsonPropertyName("start_seconds")]
    public double StartSeconds { get; set; }

    [JsonPropertyName("end_seconds")]
    public double EndSeconds { get; set; }
}

public sealed class AudioTrackPlan
{
    [JsonPropertyName("source_stream")]
    public int SourceStream { get; set; }

    [JsonPropertyName("source_codec")]
    public string SourceCodec { get; set; } = "";

    [JsonPropertyName("codec")]
    public string Codec { get; set; } = "";

    [JsonPropertyName("action")]
    public string Action { get; set; } = "encode";
}

public sealed class ExportPlanJob
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "";

    [JsonPropertyName("output")]
    public string OutputPath { get; set; } = "";

    [JsonPropertyName("codec")]
    public string Codec { get; set; } = "";

    [JsonPropertyName("video_codec")]
    public string VideoCodec { get; set; } = "";

    [JsonPropertyName("start_frame")]
    public int StartFrame { get; set; }

    [JsonPropertyName("end_frame")]
    public int EndFrame { get; set; }

    [JsonPropertyName("start_offset_frames")]
    public int? StartOffsetFrames { get; set; }

    [JsonPropertyName("end_offset_frames")]
    public int? EndOffsetFrames { get; set; }

    [JsonPropertyName("video_ranges")]
    public List<VideoRangeSpan> VideoRanges { get; set; } = new();

    [JsonPropertyName("audio_tracks")]
    public List<AudioTrackPlan> AudioTracks { get; set; } = new();
}

public sealed class ExportQueueItem : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;

    public void NotifyUpdated() =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(string.Empty));

    [JsonPropertyName("taskId")]
    public string TaskId { get; set; } = Guid.NewGuid().ToString("N")[..12];

    [JsonPropertyName("sourceId")]
    public string SourceId { get; set; } = "";

    [JsonPropertyName("sourcePath")]
    public string SourcePath { get; set; } = "";

    [JsonPropertyName("sourceFingerprint")]
    public string SourceFingerprint { get; set; } = "";

    [JsonPropertyName("workspaceDir")]
    public string WorkspaceDir { get; set; } = "";

    [JsonPropertyName("clipId")]
    public string ClipId { get; set; } = "";

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "";

    [JsonPropertyName("unit")]
    public string Unit { get; set; } = "segment";

    [JsonPropertyName("displayName")]
    public string DisplayName { get; set; } = "";

    [JsonPropertyName("outputPath")]
    public string OutputPath { get; set; } = "";

    [JsonPropertyName("collagePath")]
    public string? CollagePath { get; set; }

    [JsonPropertyName("codec")]
    public string Codec { get; set; } = "h264";

    [JsonPropertyName("container")]
    public string Container { get; set; } = "auto";

    [JsonPropertyName("audioCodec")]
    public string AudioCodec { get; set; } = "aac";

    [JsonPropertyName("audioStreams")]
    public List<int> AudioStreams { get; set; } = new();

    [JsonPropertyName("startFrame")]
    public int StartFrame { get; set; }

    [JsonPropertyName("endFrame")]
    public int EndFrame { get; set; }

    [JsonPropertyName("status")]
    public ExportTaskStatus Status { get; set; } = ExportTaskStatus.Queued;

    [JsonPropertyName("decodedFrames")]
    public int? DecodedFrames { get; set; }

    [JsonPropertyName("maxTimestampErrorSeconds")]
    public double? MaxTimestampErrorSeconds { get; set; }

    [JsonPropertyName("sourceEndsDuringClip")]
    public bool SourceEndsDuringClip { get; set; }

    [JsonPropertyName("elapsedSeconds")]
    public double ElapsedSeconds { get; set; }

    [JsonPropertyName("errorMessage")]
    public string? ErrorMessage { get; set; }

    [JsonPropertyName("generateCollage")]
    public bool GenerateCollage { get; set; } = true;

    [JsonPropertyName("collageGrid")]
    public string CollageGrid { get; set; } = "4x4";

    [JsonPropertyName("collageTheme")]
    public string CollageTheme { get; set; } = "studio-dark";

    [JsonPropertyName("filenameTemplate")]
    public string? FilenameTemplate { get; set; }

    [JsonPropertyName("releaseTag")]
    public string? ReleaseTag { get; set; }

    [JsonPropertyName("dateOverride")]
    public string? DateOverride { get; set; }

    [JsonPropertyName("videoRanges")]
    public List<VideoRangeSpan> VideoRanges { get; set; } = new();

    [JsonPropertyName("isMerged")]
    public bool IsMerged { get; set; }

    [JsonPropertyName("mergedClipIds")]
    public List<string> MergedClipIds { get; set; } = new();

    [JsonPropertyName("mergeLabel")]
    public string MergeLabel { get; set; } = "";

    private double _progressPercent;
    private string _speedText = "";
    private string _etaText = "";

    [JsonIgnore]
    public bool IsRunning => Status == ExportTaskStatus.Running;

    [JsonIgnore]
    public double ProgressPercent
    {
        get => _progressPercent;
        set
        {
            var clamped = Math.Clamp(value, 0, 100);
            if (Math.Abs(_progressPercent - clamped) < 0.05) return;
            _progressPercent = clamped;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(ProgressPercent)));
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(IsProgressKnown)));
        }
    }

    [JsonIgnore]
    public string SpeedText
    {
        get => _speedText;
        set
        {
            if (_speedText == value) return;
            _speedText = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(SpeedText)));
        }
    }

    [JsonIgnore]
    public string EtaText
    {
        get => _etaText;
        set
        {
            if (_etaText == value) return;
            _etaText = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(EtaText)));
        }
    }

    [JsonIgnore]
    public bool IsProgressKnown => IsRunning && _progressPercent > 0;

    [JsonIgnore]
    public bool CanRetry => !IsRunning && Status is ExportTaskStatus.Failed or ExportTaskStatus.Cancelled or ExportTaskStatus.Interrupted;

    [JsonIgnore]
    public bool CanRemove => !IsRunning;

    [JsonIgnore]
    public bool CanCancel => IsRunning;
}

public sealed record ExportProgressUpdate(
    double Percent,
    string SpeedText,
    double? EtaSeconds,
    int? Frame);

public sealed class SetlistEntry
{
    [JsonPropertyName("order")]
    public int Order { get; set; }

    [JsonPropertyName("artist")]
    public string Artist { get; set; } = "";

    [JsonPropertyName("title")]
    public string Title { get; set; } = "";

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "stage";

    [JsonPropertyName("notes")]
    public string Notes { get; set; } = "";

    [JsonPropertyName("matchedSegmentId")]
    public string? MatchedSegmentId { get; set; }

    [JsonPropertyName("matchStatus")]
    public string MatchStatus { get; set; } = "pending";
}

public sealed class FilmstripTile
{
    [JsonPropertyName("frame")]
    public int Frame { get; set; }

    [JsonPropertyName("seconds")]
    public double Seconds { get; set; }

    [JsonPropertyName("path")]
    public string Path { get; set; } = "";
}

public sealed class ProgressEvent
{
    [JsonPropertyName("phase")]
    public string Phase { get; set; } = "";

    [JsonPropertyName("status")]
    public string Status { get; set; } = "";

    [JsonPropertyName("run_seconds")]
    public double RunSeconds { get; set; }

    [JsonPropertyName("raw_json")]
    public string RawJson { get; set; } = "";
}

public sealed class FacePerson
{
    public string PersonId { get; set; } = "";
    public string DisplayName { get; set; } = "";
    public string GroupName { get; set; } = "";
    public List<string> Aliases { get; set; } = new();
    public int SampleCount { get; set; }
    public string? ThumbnailBase64 { get; set; }
    public string GroupBadge => string.IsNullOrWhiteSpace(GroupName) ? $"{SampleCount} samples" : $"{GroupName} · {SampleCount}";
}

public sealed class FaceScanMatch
{
    public string PersonId { get; set; } = "";
    public string DisplayName { get; set; } = "";
    public string GroupName { get; set; } = "";
    public double Score { get; set; }
    public int Frame { get; set; }
    public int MatchedFrames { get; set; }
    public bool Confirmed { get; set; }
    public string SuggestedArtist => !string.IsNullOrWhiteSpace(GroupName) ? GroupName : DisplayName;
    public string ScoreBadge => string.IsNullOrWhiteSpace(GroupName)
        ? $"{Score:P0} · #{MatchedFrames}"
        : $"{GroupName} · {Score:P0} · #{MatchedFrames}";
}

public sealed class BatchFaceScanItem
{
    public string SegmentId { get; set; } = "";
    public string SegmentTitle { get; set; } = "";
    public string Kind { get; set; } = "stage";
    public string SuggestedArtist { get; set; } = "";
    public string PersonName { get; set; } = "";
    public string GroupName { get; set; } = "";
    public double Score { get; set; }
    public int MatchedFrames { get; set; }
    public int Frame { get; set; }
    public string MatchSummary => string.IsNullOrWhiteSpace(GroupName)
        ? PersonName
        : $"{GroupName} ({PersonName})";
    public string ScoreBadge => $"{Score:P0} · #{MatchedFrames}";
}

public sealed record XRaySamplePoint(
    double TimeSeconds,
    double Music,
    double Speech,
    double Singing,
    string? Scene,
    double? Watermark,
    int FaceCount,
    string? Ocr);

public sealed class SetlistMatchPreviewItem
{
    public int Order { get; set; }
    public string Artist { get; set; } = "";
    public string Title { get; set; } = "";
    public string SegmentId { get; set; } = "";
    public string CurrentSegmentTitle { get; set; } = "";
    public double Score { get; set; }
    public bool IsMatched { get; set; }
    public string MatchMethod { get; set; } = "fuzzy";
    public string DisplayTrack => string.IsNullOrWhiteSpace(Artist) ? Title : $"{Artist} - {Title}";
    public string ScoreText => IsMatched
        ? (string.Equals(MatchMethod, "order_interpolated", StringComparison.OrdinalIgnoreCase)
            ? $"≈ {Score:P0}"
            : $"{Score:P0}")
        : "—";
}
