using Avalonia.Media.Imaging;
using CommunityToolkit.Mvvm.ComponentModel;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.ViewModels;

public sealed partial class FacePersonRowViewModel : ViewModelBase
{
    public FacePerson Model { get; }

    [ObservableProperty] private bool _isSelected;
    [ObservableProperty] private Bitmap? _thumbnail;

    public FacePersonRowViewModel(FacePerson model, Bitmap? thumbnail = null)
    {
        Model = model;
        _thumbnail = thumbnail;
    }

    public string PersonId => Model.PersonId;
    public string DisplayName => Model.DisplayName;
    public string GroupName => Model.GroupName;
    public int SampleCount => Model.SampleCount;
    public string GroupBadge => Model.GroupBadge;
    public bool HasThumbnail => Thumbnail is not null;
    public bool NoThumbnail => Thumbnail is null;
    public string InitialLetter => string.IsNullOrWhiteSpace(DisplayName)
        ? "?"
        : DisplayName.Trim()[..1].ToUpperInvariant();
}

public sealed class DetectedFaceTileViewModel
{
    public int FaceNumber { get; init; }
    public double Confidence { get; init; }
    public Bitmap? Thumbnail { get; init; }
    public bool HasThumbnail => Thumbnail is not null;
    public string LabelText => $"#{FaceNumber}";
    public string ConfidenceText => $"{Confidence:P0}";
}
