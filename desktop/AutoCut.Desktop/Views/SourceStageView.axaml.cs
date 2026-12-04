using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AutoCut.Core.Models;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class SourceStageView : UserControl
{
    public SourceStageView()
    {
        InitializeComponent();
    }

    private MainWindowViewModel? Vm => DataContext as MainWindowViewModel;

    private async void OnImportMediaClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return;
        var files = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Import Broadcast Video",
            AllowMultiple = true,
            FileTypeFilter =
            [
                new FilePickerFileType("Video Files") { Patterns = ["*.mkv", "*.mp4", "*.ts", "*.m2ts", "*.mov", "*.webm"] },
                FilePickerFileTypes.All
            ]
        });
        foreach (var file in files)
        {
            var path = file.TryGetLocalPath();
            if (!string.IsNullOrWhiteSpace(path))
                await Vm.ImportMediaFileAsync(path);
        }
    }

    private async void OnImportSetlistClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return;
        var files = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Import Setlist CSV",
            AllowMultiple = false,
            FileTypeFilter = [new FilePickerFileType("CSV") { Patterns = ["*.csv"] }]
        });
        var path = files.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            await Vm.ImportSetlistCsvAsync(path);
    }

    private void OnSourceOpenCutClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: EventSource src } && Vm is not null)
            Vm.OpenSourceInCutCommand.Execute(src);
    }

    private void OnSourceSetPrimaryClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: EventSource src } && Vm is not null)
            Vm.SetPrimarySourceCommand.Execute(src);
    }

    private void OnSourceRemoveClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: EventSource src } && Vm is not null)
            Vm.RemoveSourceCommand.Execute(src);
    }
}
