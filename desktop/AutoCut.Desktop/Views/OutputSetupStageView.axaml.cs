using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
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

    private void OnInsertTokenClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string token } && DataContext is MainWindowViewModel vm)
            vm.InsertNamingTokenCommand.Execute(token);
    }

    private async void OnPickOutputFolderClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainWindowViewModel vm) return;
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return;
        var folders = await top.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = "Choose Export Output Folder",
            AllowMultiple = false
        });
        var path = folders.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            vm.OutputDirectory = path;
    }
}
