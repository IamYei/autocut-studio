using Avalonia.Controls;
using Avalonia.Interactivity;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class XRayInspectorOverlay : UserControl
{
    public XRayInspectorOverlay()
    {
        InitializeComponent();
        EvidenceCanvas.SeekRequested += sec =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.SeekSeconds(sec);
        };
    }

    private void OnNudgeStartClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { Tag: string tag } && int.TryParse(tag, out var delta))
            vm.NudgeSelectedStartFrames(delta);
    }

    private void OnNudgeEndClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainWindowViewModel vm && sender is Control { Tag: string tag } && int.TryParse(tag, out var delta))
            vm.NudgeSelectedEndFrames(delta);
    }
}
