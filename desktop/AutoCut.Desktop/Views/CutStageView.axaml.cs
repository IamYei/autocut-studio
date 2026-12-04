using System.ComponentModel;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AutoCut.Core.Models;
using AutoCut.Desktop.Controls;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class CutStageView : UserControl
{
    private MainWindowViewModel? _boundVm;
    private NativeVideoHost? _mpvHost;

    public CutStageView()
    {
        InitializeComponent();
        DataContextChanged += OnViewDataContextChanged;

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

    private MainWindowViewModel? Vm => DataContext as MainWindowViewModel;

    private void OnViewDataContextChanged(object? sender, EventArgs e)
    {
        if (_boundVm is not null)
            _boundVm.PropertyChanged -= OnVmPropertyChanged;
        _boundVm = DataContext as MainWindowViewModel;
        if (_boundVm is not null)
        {
            _boundVm.PropertyChanged += OnVmPropertyChanged;
            EnsureNativeHostIfNeeded();
        }
    }

    private void OnVmPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(MainWindowViewModel.ShouldShowNativeVideoHost))
            EnsureNativeHostIfNeeded();
    }

    /// <summary>
    /// Lazily mounts NativeVideoHost ONLY when libmpv is available and a local video file is loaded,
    /// avoiding Win32 NativeControlHost child HWND creation when empty or in exact-frame fallback mode.
    /// </summary>
    private void EnsureNativeHostIfNeeded()
    {
        if (_boundVm is null || !_boundVm.ShouldShowNativeVideoHost || _mpvHost is not null)
            return;

        try
        {
            var host = new NativeVideoHost();
            host.NativeHandleReady += handle =>
            {
                if (DataContext is MainWindowViewModel vm)
                    vm.Player.AttachWindowHandle(handle);
            };
            _mpvHost = host;
            NativeHostContainer.Child = host;
        }
        catch
        {
            // Fall back silently to FFmpeg exact-frame preview Image
            _mpvHost = null;
            NativeHostContainer.Child = null;
        }
    }

    private void OnFilterKindClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string kind } && Vm is not null)
            Vm.SegmentFilterKind = kind;
    }

    private void OnFilmstripTileClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: int frame } && Vm is not null)
            Vm.JumpToFilmstripFrameCommand.Execute(frame);
    }

    private void OnDeleteRoleClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: ParticipantRole role } && Vm is not null)
            Vm.RemoveParticipantRoleCommand.Execute(role);
    }

    private void OnDeleteTagClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: MetadataTagItem tag } && Vm is not null)
            Vm.RemoveCustomMetadataTagCommand.Execute(tag);
    }

    private void OnJumpChapterClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: ChapterItem ch } && Vm is not null)
            Vm.JumpToChapterCommand.Execute(ch);
    }

    private void OnDeleteChapterClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: ChapterItem ch } && Vm is not null)
            Vm.DeleteChapterCommand.Execute(ch);
    }

    private async void OnImportMediaFromCutClick(object? sender, RoutedEventArgs e)
    {
        if (Vm is null) return;
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return;
        var files = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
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
}
