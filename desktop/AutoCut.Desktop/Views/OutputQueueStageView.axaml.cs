using Avalonia.Controls;
using Avalonia.Interactivity;
using AutoCut.Core.Models;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class OutputQueueStageView : UserControl
{
    public OutputQueueStageView()
    {
        InitializeComponent();
    }

    private MainWindowViewModel? Vm => DataContext as MainWindowViewModel;

    private void OnRevealItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string path } && Vm is not null)
            Vm.RevealFileCommand.Execute(path);
    }

    private void OnOpenCollageItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string path } && !string.IsNullOrWhiteSpace(path) && Vm is not null)
            Vm.OpenFilePathCommand.Execute(path);
    }

    private void OnRetryItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: ExportQueueItem item } && Vm is not null)
            Vm.RetrySingleQueueItemCommand.Execute(item);
    }

    private void OnJumpToCutItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string clipId } && Vm is not null)
            Vm.JumpToClipByIdCommand.Execute(clipId);
    }
}
