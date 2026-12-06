using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class SetlistSyncOverlay : UserControl
{
    public SetlistSyncOverlay()
    {
        InitializeComponent();
    }

    private async void OnLoadSetlistFileClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainWindowViewModel vm) return;
        var topLevel = TopLevel.GetTopLevel(this);
        if (topLevel?.StorageProvider is null) return;
        var files = await topLevel.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            AllowMultiple = false,
            FileTypeFilter =
            [
                new FilePickerFileType("Setlist (CSV / TXT)") { Patterns = ["*.csv", "*.txt"] },
                FilePickerFileTypes.All
            ]
        });
        if (files.Count == 0) return;
        var path = files[0].TryGetLocalPath();
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return;
        vm.SetlistInputText = await File.ReadAllTextAsync(path);
        if (vm.PreviewSetlistSyncCommand.CanExecute(null))
            vm.PreviewSetlistSyncCommand.Execute(null);
    }
}
