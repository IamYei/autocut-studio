using System.ComponentModel;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class MainWindow : Window
{
    public MainWindow()
    {
        InitializeComponent();
        AddHandler(DragDrop.DropEvent, OnWindowDrop);
        // Tunnel routing guarantees Space/Arrow/Cut shortcuts NEVER activate a focused toolbar button.
        AddHandler(KeyDownEvent, OnWindowKeyDown, RoutingStrategies.Tunnel);
        AddHandler(KeyUpEvent, OnWindowKeyUp, RoutingStrategies.Tunnel);
        DataContextChanged += OnWindowDataContextChanged;
    }

    private MainWindowViewModel? _hookedVm;

    private void OnWindowDataContextChanged(object? sender, EventArgs e)
    {
        if (_hookedVm is not null)
            _hookedVm.PropertyChanged -= OnVmPropertyChanged;
        _hookedVm = Vm;
        if (_hookedVm is not null)
            _hookedVm.PropertyChanged += OnVmPropertyChanged;
    }

    private void OnVmPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName is nameof(MainWindowViewModel.CurrentStage) or nameof(MainWindowViewModel.HasSources))
        {
            WorkspaceHost.Opacity = 0.84;
            Dispatcher.UIThread.Post(() => WorkspaceHost.Opacity = 1.0, DispatcherPriority.Render);
        }
    }

    private MainWindowViewModel? Vm => DataContext as MainWindowViewModel;

    private async void OnWindowDrop(object? sender, DragEventArgs e)
    {
        if (Vm is null) return;
        var files = e.Data.GetFiles();
        if (files is null) return;
        foreach (var item in files)
        {
            var local = item.TryGetLocalPath();
            if (string.IsNullOrWhiteSpace(local)) continue;
            if (local.EndsWith(".autocutproj", StringComparison.OrdinalIgnoreCase))
                Vm.OpenProjectFrom(local);
            else
                await Vm.ImportMediaFileAsync(local);
        }
    }

    private void OnWindowKeyDown(object? sender, KeyEventArgs e)
    {
        if (Vm is null) return;
        if (e.Key == Key.Escape)
        {
            Vm.ShowShortcutsOverlay = false;
            Vm.ShowLicensesOverlay = false;
            Vm.ShowDiagnosticsOverlay = false;
            return;
        }

        // Suppress transport/cut shortcuts while user edits metadata text fields
        if (FocusManager?.GetFocusedElement() is TextBox)
            return;

        var ctrlOrCmd = e.KeyModifiers.HasFlag(KeyModifiers.Control) || e.KeyModifiers.HasFlag(KeyModifiers.Meta);
        var shift = e.KeyModifiers.HasFlag(KeyModifiers.Shift);

        if (ctrlOrCmd && e.Key == Key.Z)
        {
            if (shift) Vm.RedoCommand.Execute(null);
            else Vm.UndoCommand.Execute(null);
            e.Handled = true;
            return;
        }

        if (ctrlOrCmd && e.Key == Key.S)
        {
            if (!Vm.TryQuickSaveProject())
                OnSaveProjectClick(null, new RoutedEventArgs());
            e.Handled = true;
            return;
        }

        switch (e.Key)
        {
            case Key.Space:
                FocusManager?.ClearFocus();
                Vm.TogglePlayPauseCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.K when !ctrlOrCmd:
                FocusManager?.ClearFocus();
                Vm.PausePlaybackCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.Home:
                Vm.JumpToInPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.End:
                Vm.JumpToOutPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.Up:
                Vm.JumpPrevSegmentCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.Down:
                Vm.JumpNextSegmentCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.OemPlus:
            case Key.Add:
                Vm.ZoomInCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.OemMinus:
            case Key.Subtract:
                Vm.ZoomOutCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.Left:
                if (ctrlOrCmd) Vm.SeekKeyframeCommand.Execute("-1");
                else Vm.StepFrameCommand.Execute(shift ? "-30" : "-1");
                e.Handled = true;
                break;
            case Key.Right:
                if (ctrlOrCmd) Vm.SeekKeyframeCommand.Execute("1");
                else Vm.StepFrameCommand.Execute(shift ? "30" : "1");
                e.Handled = true;
                break;
            case Key.Delete:
            case Key.Back:
                Vm.MarkSelectedAsSkipCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.F when !ctrlOrCmd:
                if (Vm.HasLocalVideoFile && !Vm.IsAnalyzing)
                    Vm.AnalyzeActiveSourceCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.I when shift:
                Vm.JumpToInPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.O when shift:
                Vm.JumpToOutPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.I:
                Vm.SetInPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.O:
                Vm.SetOutPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.S when !ctrlOrCmd:
                Vm.SplitAtPlayheadCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.N when !ctrlOrCmd:
                Vm.AddSegmentAtPlayheadCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.M:
                Vm.MergeWithNextCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.C when !ctrlOrCmd:
                Vm.AddChapterToSelectedCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.L:
                Vm.ToggleLoopCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.OemOpenBrackets:
                Vm.JumpPrevNeedsReviewCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.OemCloseBrackets:
                Vm.JumpNextNeedsReviewCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.D1:
                Vm.SwitchStageCommand.Execute("Source");
                e.Handled = true;
                break;
            case Key.D2:
                Vm.SwitchStageCommand.Execute("Cut");
                e.Handled = true;
                break;
            case Key.D3:
                Vm.SwitchStageCommand.Execute("OutputSetup");
                e.Handled = true;
                break;
            case Key.D4:
                Vm.SwitchStageCommand.Execute("Output");
                e.Handled = true;
                break;
            case Key.OemQuestion when shift:
                Vm.ToggleShortcutsCommand.Execute(null);
                e.Handled = true;
                break;
        }
    }

    private void OnWindowKeyUp(object? sender, KeyEventArgs e)
    {
        if (FocusManager?.GetFocusedElement() is TextBox)
            return;
        if (e.Key is Key.Space or Key.Left or Key.Right or Key.Up or Key.Down
            or Key.Home or Key.End or Key.K
            or Key.OemPlus or Key.Add or Key.OemMinus or Key.Subtract
            or Key.I or Key.O or Key.S or Key.N or Key.M or Key.L)
            e.Handled = true;
    }

    private async void OnOpenVideoClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = AutoCut.Desktop.Localization.LocalizationService.Instance["Source.AddFile"],
            AllowMultiple = true,
            FileTypeFilter =
            [
                new FilePickerFileType(AutoCut.Desktop.Localization.LocalizationService.Instance["Common.VideoFiles"]) { Patterns = ["*.mkv", "*.mp4", "*.ts", "*.m2ts", "*.mov", "*.webm"] },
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

    private async void OnOpenProjectClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = AutoCut.Desktop.Localization.LocalizationService.Instance["TopBar.OpenProject"],
            AllowMultiple = false,
            FileTypeFilter = [new FilePickerFileType("AutoCut Project") { Patterns = ["*.autocutproj"] }]
        });
        var path = files.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            Vm.OpenProjectFrom(path);
    }

    private async void OnSaveProjectClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var file = await StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = AutoCut.Desktop.Localization.LocalizationService.Instance["TopBar.SaveProject"],
            DefaultExtension = "autocutproj",
            SuggestedFileName = $"{(string.IsNullOrWhiteSpace(Vm.EventName) ? "AutoCutProject" : Vm.EventName)}.autocutproj"
        });
        var path = file?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            Vm.SaveProjectTo(path);
    }
}
