using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AutoCut.Core.Models;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class OutputSetupStageView : UserControl
{
    public OutputSetupStageView()
    {
        InitializeComponent();
        RenderAnalyzerBar.FrameClicked += frame =>
        {
            if (DataContext is MainWindowViewModel vm)
            {
                vm.JumpToFrame(frame);
                vm.SwitchStageCommand.Execute("Cut");
            }
        };
    }

    private MainWindowViewModel? Vm => DataContext as MainWindowViewModel;

    private void OnInsertTokenClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string token } && Vm is not null)
            Vm.InsertNamingTokenCommand.Execute(token);
    }

    private void OnJumpToPreviewClipClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string clipId } && Vm is not null)
            Vm.JumpToClipByIdCommand.Execute(clipId);
    }

    private void OnAudioTrackUpClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: AudioStreamInfo track } && Vm is not null)
            Vm.MoveAudioTrackUpCommand.Execute(track);
    }

    private void OnAudioTrackDownClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: AudioStreamInfo track } && Vm is not null)
            Vm.MoveAudioTrackDownCommand.Execute(track);
    }

    private void OnRevealQueueItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string path } && Vm is not null)
            Vm.RevealFileCommand.Execute(path);
    }

    private void OnOpenQueueCollageClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string path } && !string.IsNullOrWhiteSpace(path) && Vm is not null)
            Vm.OpenFilePathCommand.Execute(path);
    }

    private void OnRetryQueueItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: ExportQueueItem item } && Vm is not null)
            Vm.RetrySingleQueueItemCommand.Execute(item);
    }

    private void OnRemoveQueueItemClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: ExportQueueItem item } && Vm is not null)
            Vm.RemoveQueueItemCommand.Execute(item);
    }

    private async void OnPickOutputFolderClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return;
        var folders = await top.StorageProvider.OpenFolderPickerAsync(new Avalonia.Platform.Storage.FolderPickerOpenOptions
        {
            Title = AutoCut.Desktop.Localization.LocalizationService.Instance["OutputSetup.PickFolderTitle"],
            AllowMultiple = false
        });
        var path = folders.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            Vm.OutputDirectory = path;
    }
}
