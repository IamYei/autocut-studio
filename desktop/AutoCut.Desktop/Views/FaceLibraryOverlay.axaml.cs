using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AutoCut.Core.Models;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class FaceLibraryOverlay : UserControl
{
    public FaceLibraryOverlay()
    {
        InitializeComponent();
    }

    private void OnEnrollDetectedFaceClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: DetectedFaceTileViewModel tile })
            _ = vm.EnrollDetectedFaceAsync(tile);
    }

    private void OnEnrollCurrentFrameClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FacePersonRowViewModel person })
            _ = vm.EnrollPersonFromCurrentFrameAsync(person);
    }

    private void OnEnrollStageClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FacePersonRowViewModel person })
            _ = vm.EnrollPersonFromSelectedStageAsync(person);
    }

    private async void OnEnrollPhotoClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainWindowViewModel vm || sender is not Control { DataContext: FacePersonRowViewModel person })
            return;
        var topLevel = TopLevel.GetTopLevel(this);
        if (topLevel?.StorageProvider is null) return;
        var files = await topLevel.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            AllowMultiple = false,
            FileTypeFilter =
            [
                new FilePickerFileType("Images") { Patterns = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"] },
                FilePickerFileTypes.All
            ]
        });
        if (files.Count == 0) return;
        var path = files[0].TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            await vm.EnrollPersonFromImageFileAsync(person, path);
    }

    private void OnRemovePersonClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FacePersonRowViewModel person })
            _ = vm.RemoveFacePersonAsync(person);
    }

    private void OnApplyFaceArtistClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FaceScanMatch match })
            vm.ApplyFaceMatchArtistToSelected(match);
    }

    private void OnApplyBatchFaceMatchClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: BatchFaceScanItem item })
            vm.ApplySingleBatchFaceMatch(item);
    }
}
