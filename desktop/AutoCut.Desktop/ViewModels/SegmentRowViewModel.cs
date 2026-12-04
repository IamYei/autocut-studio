using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.ViewModels;

public sealed partial class SegmentRowViewModel : ObservableObject
{
    public SegmentItem Model { get; }

    [ObservableProperty] private bool _isSelectedForExport;
    [ObservableProperty] private string _kind;
    [ObservableProperty] private string _artist;
    [ObservableProperty] private string _title;
    [ObservableProperty] private string _filenameLabel;
    [ObservableProperty] private string _eventName;
    [ObservableProperty] private string _award;
    [ObservableProperty] private string _notes;
    [ObservableProperty] private string _state;
    [ObservableProperty] private bool _includeAdjacentIntro;

    public ObservableCollection<ChapterItem> Chapters { get; }
    public ObservableCollection<ParticipantRole> Roles { get; }

    public SegmentRowViewModel(SegmentItem model, bool selectedForExport = false)
    {
        Model = model;
        _isSelectedForExport = selectedForExport;
        _kind = model.Kind;
        _artist = model.Artist ?? "";
        _title = model.Title ?? "";
        _filenameLabel = model.FilenameLabel ?? "";
        _eventName = model.Event ?? "";
        _award = model.Award ?? "";
        _notes = model.Notes ?? "";
        _state = model.State;
        _includeAdjacentIntro = model.IncludeAdjacentIntro;
        Chapters = new ObservableCollection<ChapterItem>(model.Chapters);
        Roles = new ObservableCollection<ParticipantRole>(model.Roles);
    }

    public string Id => Model.Id;
    public int StartFrame => Model.StartFrame;
    public int EndFrame => Model.EndFrame;
    public double StartSeconds => Model.StartSeconds;
    public double EndSeconds => Model.EndSeconds;
    public bool SourceEndsDuringClip => Model.SourceEndsDuringClip;
    public string? RelatedStageId => Model.RelatedStageId;

    public string TimeRangeText =>
        $"{TimeSpan.FromSeconds(StartSeconds):hh\\:mm\\:ss} – {TimeSpan.FromSeconds(EndSeconds):hh\\:mm\\:ss}";

    public string DurationText =>
        TimeSpan.FromSeconds(Math.Max(0, EndSeconds - StartSeconds)).ToString(@"mm\:ss");

    public string DisplayTitle => Model.DisplayTitle;
    public bool IsConfirmed => string.Equals(State, "confirmed", StringComparison.OrdinalIgnoreCase);

    public string BadgeColorHex => Kind.ToLowerInvariant() switch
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
        Model.Kind = Kind;
        Model.Artist = string.IsNullOrWhiteSpace(Artist) ? null : Artist.Trim();
        Model.Title = string.IsNullOrWhiteSpace(Title) ? null : Title.Trim();
        Model.FilenameLabel = string.IsNullOrWhiteSpace(FilenameLabel) ? null : FilenameLabel.Trim();
        Model.Event = string.IsNullOrWhiteSpace(EventName) ? null : EventName.Trim();
        Model.Award = string.IsNullOrWhiteSpace(Award) ? null : Award.Trim();
        Model.Notes = string.IsNullOrWhiteSpace(Notes) ? null : Notes.Trim();
        Model.State = State;
        Model.IncludeAdjacentIntro = IncludeAdjacentIntro;
        Model.Chapters = Chapters.ToList();
        Model.Roles = Roles.ToList();
        OnPropertyChanged(nameof(DisplayTitle));
        OnPropertyChanged(nameof(IsConfirmed));
        OnPropertyChanged(nameof(BadgeColorHex));
    }

    partial void OnKindChanged(string value) => SyncBackToModel();
    partial void OnArtistChanged(string value) => SyncBackToModel();
    partial void OnTitleChanged(string value) => SyncBackToModel();
    partial void OnFilenameLabelChanged(string value) => SyncBackToModel();
    partial void OnEventNameChanged(string value) => SyncBackToModel();
    partial void OnAwardChanged(string value) => SyncBackToModel();
    partial void OnNotesChanged(string value) => SyncBackToModel();
    partial void OnStateChanged(string value) => SyncBackToModel();
    partial void OnIncludeAdjacentIntroChanged(bool value) => SyncBackToModel();
}
