using System.Collections.ObjectModel;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using CommunityToolkit.Mvvm.ComponentModel;
using AutoCut.Core.Models;
using AutoCut.Desktop.Converters;

namespace AutoCut.Desktop.ViewModels;

public sealed partial class MetadataTagItem : ObservableObject
{
    [ObservableProperty] private string _key = "";
    [ObservableProperty] private string _value = "";
}

public sealed class FilmstripItemViewModel
{
    public int Frame { get; init; }
    public double Seconds { get; init; }
    public Bitmap? Thumbnail { get; init; }
    public string TimeLabel => TimeSpan.FromSeconds(Math.Clamp(Seconds, 0, 864000)).ToString(@"mm\:ss");
}

public sealed partial class SegmentRowViewModel : ObservableObject
{
    public SegmentItem Model { get; }

    [ObservableProperty] private bool _isSelectedForExport;
    [ObservableProperty] private string _kind;
    [ObservableProperty] private string _artist;
    [ObservableProperty] private string _artistAliases;
    [ObservableProperty] private string _title;
    [ObservableProperty] private string _filenameLabel;
    [ObservableProperty] private string _eventName;
    [ObservableProperty] private string _award;
    [ObservableProperty] private string _notes;
    [ObservableProperty] private string _startNote;
    [ObservableProperty] private string _endNote;
    [ObservableProperty] private string _state;
    [ObservableProperty] private bool _includeAdjacentIntro;
    [ObservableProperty] private bool _kindVerified;
    [ObservableProperty] private bool _boundaryVerified;
    [ObservableProperty] private bool _identityVerified;
    [ObservableProperty] private double _padBeforeSeconds;
    [ObservableProperty] private double _padAfterSeconds;
    [ObservableProperty] private string _relatedStageId;
    [ObservableProperty] private string _renderedFileName = "";
    [ObservableProperty] private bool _hasNameConflict;

    public ObservableCollection<ChapterItem> Chapters { get; }
    public ObservableCollection<ParticipantRole> Roles { get; }
    public ObservableCollection<MetadataTagItem> CustomMetadataEntries { get; }

    public SegmentRowViewModel(SegmentItem model, bool selectedForExport = false)
    {
        Model = model;
        _isSelectedForExport = selectedForExport;
        _kind = model.Kind ?? "unclassified";
        _artist = model.Artist ?? "";
        _artistAliases = model.ArtistAliases ?? "";
        _title = model.Title ?? "";
        _filenameLabel = model.FilenameLabel ?? "";
        _eventName = model.Event ?? "";
        _award = model.Award ?? "";
        _notes = model.Notes ?? "";
        _startNote = model.StartNote ?? "";
        _endNote = model.EndNote ?? "";
        _state = model.State ?? "needs_review";
        _includeAdjacentIntro = model.IncludeAdjacentIntro;
        _kindVerified = model.KindVerified;
        _boundaryVerified = model.BoundaryVerified;
        _identityVerified = model.IdentityVerified;
        _padBeforeSeconds = model.PadBeforeSeconds;
        _padAfterSeconds = model.PadAfterSeconds;
        _relatedStageId = model.RelatedStageId ?? "";
        Chapters = new ObservableCollection<ChapterItem>(model.Chapters);
        Roles = new ObservableCollection<ParticipantRole>(model.Roles);
        CustomMetadataEntries = new ObservableCollection<MetadataTagItem>(
            model.CustomMetadata.Select(kv => new MetadataTagItem { Key = kv.Key, Value = kv.Value }));
    }

    public string Id => Model.Id;
    public int StartFrame => Model.StartFrame;
    public int EndFrame => Model.EndFrame;
    public double StartSeconds => double.IsFinite(Model.StartSeconds) ? Math.Max(0, Model.StartSeconds) : 0;
    public double EndSeconds => double.IsFinite(Model.EndSeconds) ? Math.Max(StartSeconds, Model.EndSeconds) : StartSeconds;
    public bool SourceEndsDuringClip => Model.SourceEndsDuringClip;

    public string TimeRangeText =>
        $"{TimeSpan.FromSeconds(Math.Min(StartSeconds, 864000)):hh\\:mm\\:ss} – {TimeSpan.FromSeconds(Math.Min(EndSeconds, 864000)):hh\\:mm\\:ss}";

    public string DurationText =>
        TimeSpan.FromSeconds(Math.Clamp(EndSeconds - StartSeconds, 0, 864000)).ToString(@"mm\:ss");

    public string FrameRangeText => $"#{StartFrame:N0} – #{EndFrame:N0} ({Math.Max(0, EndFrame - StartFrame):N0}f)";

    public string DisplayTitle => Model.DisplayTitle;
    public bool IsConfirmed => string.Equals(State, "confirmed", StringComparison.OrdinalIgnoreCase);
    public IBrush CategoryBrush => KindToBrushConverter.Resolve(Kind);

    public string LockStatusBadge
    {
        get
        {
            var count = (KindVerified ? 1 : 0) + (BoundaryVerified ? 1 : 0) + (IdentityVerified ? 1 : 0);
            if (IsConfirmed || count == 3) return "VERIFIED";
            if (count > 0) return $"{count}/3 LOCK";
            return "REVIEW";
        }
    }

    public string BadgeColorHex => (Kind ?? "").ToLowerInvariant() switch
    {
        "stage" => "#FF4D6D",
        "encore" => "#22C55E",
        "mc" => "#38BDF8",
        "interview" => "#06B6D4",
        "award" => "#FFB020",
        "vcr" or "intro" => "#A78BFA",
        "ad" => "#9F1239",
        "red_carpet" => "#F97316",
        _ => "#475569"
    };

    public void SyncBackToModel()
    {
        Model.Kind = string.IsNullOrWhiteSpace(Kind) ? "unclassified" : Kind;
        Model.Artist = string.IsNullOrWhiteSpace(Artist) ? null : Artist.Trim();
        Model.ArtistAliases = string.IsNullOrWhiteSpace(ArtistAliases) ? null : ArtistAliases.Trim();
        Model.Title = string.IsNullOrWhiteSpace(Title) ? null : Title.Trim();
        Model.FilenameLabel = string.IsNullOrWhiteSpace(FilenameLabel) ? null : FilenameLabel.Trim();
        Model.Event = string.IsNullOrWhiteSpace(EventName) ? null : EventName.Trim();
        Model.Award = string.IsNullOrWhiteSpace(Award) ? null : Award.Trim();
        Model.Notes = string.IsNullOrWhiteSpace(Notes) ? null : Notes.Trim();
        Model.StartNote = string.IsNullOrWhiteSpace(StartNote) ? null : StartNote.Trim();
        Model.EndNote = string.IsNullOrWhiteSpace(EndNote) ? null : EndNote.Trim();
        Model.State = string.IsNullOrWhiteSpace(State) ? "needs_review" : State;
        Model.IncludeAdjacentIntro = IncludeAdjacentIntro;
        Model.KindVerified = KindVerified;
        Model.BoundaryVerified = BoundaryVerified;
        Model.IdentityVerified = IdentityVerified;
        Model.PadBeforeSeconds = double.IsFinite(PadBeforeSeconds) ? Math.Clamp(PadBeforeSeconds, 0, 30) : 0;
        Model.PadAfterSeconds = double.IsFinite(PadAfterSeconds) ? Math.Clamp(PadAfterSeconds, 0, 30) : 0;
        Model.RelatedStageId = string.IsNullOrWhiteSpace(RelatedStageId) ? null : RelatedStageId.Trim();
        Model.Chapters = Chapters.ToList();
        Model.Roles = Roles.ToList();

        var custom = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var entry in CustomMetadataEntries)
        {
            if (!string.IsNullOrWhiteSpace(entry.Key) && !string.IsNullOrWhiteSpace(entry.Value))
                custom[entry.Key.Trim()] = entry.Value.Trim();
        }
        Model.CustomMetadata = custom;

        // Keep ManualLockedFields synchronized with independent PRD review locks
        var locked = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (KindVerified) locked.Add("kind");
        if (BoundaryVerified) locked.Add("boundaries");
        if (IdentityVerified) locked.Add("identity");
        if (KindVerified && BoundaryVerified && IdentityVerified)
        {
            locked.Add("all");
            if (Model.State == "needs_review")
                Model.State = "confirmed";
        }
        Model.ManualLockedFields = locked.ToList();

        OnPropertyChanged(nameof(DisplayTitle));
        OnPropertyChanged(nameof(IsConfirmed));
        OnPropertyChanged(nameof(CategoryBrush));
        OnPropertyChanged(nameof(LockStatusBadge));
        OnPropertyChanged(nameof(BadgeColorHex));
    }

    partial void OnKindChanged(string value) => SyncBackToModel();
    partial void OnArtistChanged(string value) => SyncBackToModel();
    partial void OnArtistAliasesChanged(string value) => SyncBackToModel();
    partial void OnTitleChanged(string value) => SyncBackToModel();
    partial void OnFilenameLabelChanged(string value) => SyncBackToModel();
    partial void OnEventNameChanged(string value) => SyncBackToModel();
    partial void OnAwardChanged(string value) => SyncBackToModel();
    partial void OnNotesChanged(string value) => SyncBackToModel();
    partial void OnStartNoteChanged(string value) => SyncBackToModel();
    partial void OnEndNoteChanged(string value) => SyncBackToModel();
    partial void OnStateChanged(string value) => SyncBackToModel();
    partial void OnIncludeAdjacentIntroChanged(bool value) => SyncBackToModel();
    partial void OnKindVerifiedChanged(bool value) => SyncBackToModel();
    partial void OnBoundaryVerifiedChanged(bool value) => SyncBackToModel();
    partial void OnIdentityVerifiedChanged(bool value) => SyncBackToModel();
    partial void OnPadBeforeSecondsChanged(double value) => SyncBackToModel();
    partial void OnPadAfterSecondsChanged(double value) => SyncBackToModel();
    partial void OnRelatedStageIdChanged(string value) => SyncBackToModel();
}
