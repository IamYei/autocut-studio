using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AutoCut.Core.Models;
using AutoCut.Desktop.ViewModels;

namespace AutoCut.Desktop.Views;

public partial class CutStageView : UserControl
{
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
                vm.SelectSegmentById(segId, jumpToStart: false);
        };
        RibbonTimeline.SegmentEdgeTrimRequested += (segId, isStart, frame, commit) =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.TrimSegmentEdge(segId, isStart, frame, commit);
        };
    }

    private MainWindowViewModel? Vm => DataContext as MainWindowViewModel;

    private void OnViewDataContextChanged(object? sender, EventArgs e)
    {
        // Attach the inline libmpv Render API player directly to MpvVideoSurface (zero popup window on macOS/Windows/Linux)
        VideoSurface.AttachPlayer(Vm?.Player);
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
