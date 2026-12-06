using Avalonia.Controls;
using Avalonia.Interactivity;
using AutoCut.Core.Models;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class FaceLibraryOverlay : UserControl
{
    public FaceLibraryOverlay()
    {
        InitializeComponent();
    }

    private void OnEnrollCurrentFrameClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FacePerson person })
            _ = vm.EnrollPersonFromCurrentFrameAsync(person);
    }

    private void OnRemovePersonClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FacePerson person })
            _ = vm.RemoveFacePersonAsync(person);
    }

    private void OnApplyFaceArtistClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { DataContext: FaceScanMatch match })
            vm.ApplyFaceMatchArtistToSelected(match);
    }
}
