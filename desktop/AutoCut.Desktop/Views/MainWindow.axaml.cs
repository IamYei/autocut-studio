using System.ComponentModel;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using Avalonia.VisualTree;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class MainWindow : Window
{
    public MainWindow()
    {
        InitializeComponent();
        if (OperatingSystem.IsMacOS())
        {
            ExtendClientAreaToDecorationsHint = true;
            ExtendClientAreaChromeHints = Avalonia.Platform.ExtendClientAreaChromeHints.PreferSystemChrome;
            ExtendClientAreaTitleBarHeightHint = 46;
        }
        AddHandler(DragDrop.DragOverEvent, OnWindowDragOver);
        AddHandler(DragDrop.DragLeaveEvent, OnWindowDragLeave);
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

    private void OnWindowDragOver(object? sender, DragEventArgs e)
    {
        if (Vm is null) return;
        if (e.Data.Contains(DataFormats.Files))
        {
            e.DragEffects = DragDropEffects.Copy;
            Vm.IsDragOver = true;
        }
    }

    private void OnWindowDragLeave(object? sender, DragEventArgs e)
    {
        if (Vm is not null)
            Vm.IsDragOver = false;
    }

    private async void OnWindowDrop(object? sender, DragEventArgs e)
    {
        if (Vm is null) return;
        Vm.IsDragOver = false;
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
            // If typing in a TextBox, release focus first so playback shortcuts work immediately
            if (FocusManager?.GetFocusedElement() is TextBox)
            {
                FocusManager.ClearFocus();
                e.Handled = true;
                return;
            }
            Vm.ShowShortcutsOverlay = false;
            Vm.ShowLicensesOverlay = false;
            Vm.ShowDiagnosticsOverlay = false;
            Vm.ShowSettingsOverlay = false;
            Vm.ShowXRayOverlay = false;
            Vm.ShowFaceLibraryOverlay = false;
            Vm.ShowSetlistOverlay = false;
            e.Handled = true;
            return;
        }

        // Suppress shortcuts while typing or navigating dropdowns/lists,
        // but allow Enter in single-line TextBox to commit & release focus back to timeline!
        var focused = FocusManager?.GetFocusedElement();
        if (focused is TextBox tb)
        {
            if (e.Key == Key.Enter && !tb.AcceptsReturn)
            {
                FocusManager?.ClearFocus();
                e.Handled = true;
            }
            return;
        }
        if (focused is ComboBox or ComboBoxItem)
            return;

        var ctrlOrCmd = e.KeyModifiers.HasFlag(KeyModifiers.Control) || e.KeyModifiers.HasFlag(KeyModifiers.Meta);
        var shift = e.KeyModifiers.HasFlag(KeyModifiers.Shift);

        if (ctrlOrCmd && e.Key == Key.S)
        {
            if (!Vm.TryQuickSaveProject())
                OnSaveProjectClick(null, new RoutedEventArgs());
            e.Handled = true;
            return;
        }

        switch (e.Key)
        {
            case Key.D1 when !ctrlOrCmd:
                Vm.SwitchStageCommand.Execute("Source");
                e.Handled = true;
                return;
            case Key.D2 when !ctrlOrCmd:
                Vm.SwitchStageCommand.Execute("Cut");
                e.Handled = true;
                return;
            case Key.D3 when !ctrlOrCmd:
                Vm.SwitchStageCommand.Execute("OutputSetup");
                e.Handled = true;
                return;
            case Key.OemQuestion when shift:
                Vm.ToggleShortcutsCommand.Execute(null);
                e.Handled = true;
                return;
        }

        // All editing, transport, zoom & timeline shortcuts are scoped strictly to Cut stage
        if (!Vm.IsCutStage)
            return;

        if (e.Key is Key.Up or Key.Down && focused is ListBoxItem)
            return;

        if (ctrlOrCmd && e.Key == Key.Z)
        {
            if (shift) Vm.RedoCommand.Execute(null);
            else Vm.UndoCommand.Execute(null);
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
            case Key.J when !ctrlOrCmd:
                FocusManager?.ClearFocus();
                Vm.StepSecondsCommand.Execute("-1");
                e.Handled = true;
                break;
            case Key.K when !ctrlOrCmd:
                FocusManager?.ClearFocus();
                Vm.PausePlaybackCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.L when !ctrlOrCmd && shift:
                Vm.ToggleLoopCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.L when !ctrlOrCmd:
                FocusManager?.ClearFocus();
                Vm.CycleShuttleForwardCommand.Execute(null);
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
            case Key.Z when !ctrlOrCmd && !shift:
                Vm.ZoomToFitCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.E when !ctrlOrCmd:
                Vm.OpenXRayCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.Left:
                if (ctrlOrCmd) Vm.SeekKeyframeCommand.Execute("-1");
                else if (shift) Vm.StepSecondsCommand.Execute("-1");
                else Vm.StepFrameCommand.Execute("-1");
                e.Handled = true;
                break;
            case Key.Right:
                if (ctrlOrCmd) Vm.SeekKeyframeCommand.Execute("1");
                else if (shift) Vm.StepSecondsCommand.Execute("1");
                else Vm.StepFrameCommand.Execute("1");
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
            case Key.I when shift && !ctrlOrCmd:
                Vm.JumpToInPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.O when shift && !ctrlOrCmd:
                Vm.JumpToOutPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.I when !ctrlOrCmd:
                Vm.SetInPointCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.O when !ctrlOrCmd:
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
            case Key.M when shift && !ctrlOrCmd:
                Vm.MergeWithPreviousCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.M when !ctrlOrCmd:
                Vm.MergeWithNextCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.X when !ctrlOrCmd:
                Vm.ToggleKeepSelectedCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.D when !ctrlOrCmd:
                Vm.ToggleMetadataDrawerCommand.Execute(null);
                e.Handled = true;
                break;
            case Key.C when !ctrlOrCmd:
                Vm.AddChapterToSelectedCommand.Execute(null);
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
        }
    }

    private void OnWindowKeyUp(object? sender, KeyEventArgs e)
    {
        if (Vm is null || !Vm.IsCutStage)
            return;
        var focused = FocusManager?.GetFocusedElement();
        if (focused is TextBox or ComboBox or ComboBoxItem)
            return;
        if (e.Key is Key.Space or Key.Left or Key.Right or Key.Up or Key.Down
            or Key.Home or Key.End or Key.J or Key.K or Key.L or Key.Z or Key.E
            or Key.OemPlus or Key.Add or Key.OemMinus or Key.Subtract
            or Key.I or Key.O or Key.S or Key.N or Key.M or Key.C or Key.X or Key.D)
            e.Handled = true;
    }

    private void OnTopBarPointerPressed(object? sender, PointerPressedEventArgs e)
    {
        if (!OperatingSystem.IsMacOS())
            return;
        if (!e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
            return;
        if (e.Source is Control ctrl &&
            (ctrl is Button or ComboBox || ctrl.FindAncestorOfType<Button>() is not null || ctrl.FindAncestorOfType<ComboBox>() is not null))
            return;
        if (e.ClickCount == 2)
            WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
        else
            BeginMoveDrag(e);
    }

    private void OnOverlayBackdropPointerPressed(object? sender, PointerPressedEventArgs e)
    {
        if (Vm is null || sender is not Border backdrop || !ReferenceEquals(e.Source, backdrop))
            return;

        if (ReferenceEquals(backdrop, ShortcutsBackdrop))
            Vm.ShowShortcutsOverlay = false;
        else if (ReferenceEquals(backdrop, DiagnosticsBackdrop))
            Vm.ShowDiagnosticsOverlay = false;
        else if (ReferenceEquals(backdrop, LicensesBackdrop))
            Vm.ShowLicensesOverlay = false;
        else if (ReferenceEquals(backdrop, SettingsBackdrop))
            Vm.ShowSettingsOverlay = false;
        else if (ReferenceEquals(backdrop, XRayBackdrop))
            Vm.ShowXRayOverlay = false;
        else if (ReferenceEquals(backdrop, FaceLibraryBackdrop))
            Vm.ShowFaceLibraryOverlay = false;
        else if (ReferenceEquals(backdrop, SetlistBackdrop))
            Vm.ShowSetlistOverlay = false;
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

    private async void OnPickDefaultOutputFolderClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var folders = await StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = AutoCut.Desktop.Localization.LocalizationService.Instance["OutputSetup.PickFolderTitle"],
            AllowMultiple = false
        });
        var path = folders.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            Vm.OutputDirectory = path;
    }
}
