using Avalonia.Controls;
using Avalonia.Interactivity;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class CutStageView : UserControl
{
    public CutStageView()
    {
        InitializeComponent();
        MpvHost.NativeHandleReady += handle =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.Player.AttachWindowHandle(handle);
        };
        RibbonTimeline.ScrubFrameRequested += frame =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.JumpToFrame(frame);
        };
        RibbonTimeline.SegmentClicked += segId =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.SelectSegmentById(segId);
        };
    }

    private void OnFilterKindClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string kind } && DataContext is MainWindowViewModel vm)
            vm.SegmentFilterKind = kind;
    }
}
