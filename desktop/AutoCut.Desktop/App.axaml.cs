using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using Avalonia.Threading;
using AutoCut.Core.Models;
using AutoCut.Desktop.Localization;
using AutoCut.Desktop.ViewModels;
using AutoCut.Desktop.Views;

namespace AutoCut.Desktop;

public partial class App : Application
{
    public override void Initialize()
    {
        AvaloniaXamlLoader.Load(this);
    }

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            var vm = new MainWindowViewModel();
            var win = new MainWindow
            {
                DataContext = vm
            };
            desktop.MainWindow = win;
            desktop.ShutdownRequested += (_, _) => vm.Dispose();

            if (Program.IsSmokeTest)
            {
                win.Opened += (_, _) =>
                {
                    Dispatcher.UIThread.Post(async () =>
                    {
                        try
                        {
                            // 1. Verify i18n catalogs actually loaded in NativeAOT
                            var zh = LocalizationService.Instance["Stage.Source"];
                            var cutEmpty = LocalizationService.Instance["Cut.EmptyTitle"];
                            if (zh == "Stage.Source" || cutEmpty == "Cut.EmptyTitle")
                                throw new InvalidOperationException("Localization catalogs failed to load from embedded resources.");

                            // 2. Regression test: cycle ALL 4 stages in EMPTY STATE (ActiveSource == null)
                            //    with real render ticks so CutStageView empty state is laid out & painted!
                            foreach (var stage in Enum.GetValues<WorkspaceStage>())
                            {
                                vm.CurrentStage = stage;
                                await Task.Delay(90);
                            }

                            // 3. Load demo project, verify auto-matched metadata, edit PRD fields, and re-cycle all stages
                            vm.LoadDemoProjectCommand.Execute(null);
                            if (vm.AllSegments.Count == 0 || vm.SelectedSegment is null)
                                throw new InvalidOperationException("Demo project failed to populate segments.");

                            vm.NewRoleName = "Karina";
                            vm.AddParticipantRoleCommand.Execute(null);
                            vm.NewTagKey = "NETWORK";
                            vm.NewTagValue = "KBS2";
                            vm.AddCustomMetadataTagCommand.Execute(null);
                            vm.NewChapterTitle = "Intro";
                            vm.AddChapterToSelectedCommand.Execute(null);
                            vm.ApplyEventMetadataToAllSegmentsCommand.Execute(null);
                            vm.ConfirmSelectedSegmentCommand.Execute(null);

                            foreach (var stage in Enum.GetValues<WorkspaceStage>())
                            {
                                vm.CurrentStage = stage;
                                await Task.Delay(90);
                            }

                            Console.WriteLine($"AUTOCUT_SMOKE_OK edition={vm.Edition.BadgeText} segments={vm.AllSegments.Count} event={vm.EventName} date={vm.BroadcastDate} container={vm.ResolvedContainerExt} zh={zh}");
                            desktop.Shutdown(0);
                        }
                        catch (Exception ex)
                        {
                            Console.Error.WriteLine($"AUTOCUT_SMOKE_FAILED: {ex}");
                            desktop.Shutdown(2);
                        }
                    }, DispatcherPriority.ApplicationIdle);
                };
            }
            else
            {
                win.Opened += (_, _) =>
                {
                    _ = vm.CheckEnvironmentAsync();
                };
            }
        }

        base.OnFrameworkInitializationCompleted();
    }
}
