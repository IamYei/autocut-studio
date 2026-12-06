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

            if (!Program.IsSmokeTest)
            {
                Dispatcher.UIThread.UnhandledException += (_, args) =>
                {
                    Program.WriteCrashLog("UIThread.UnhandledException", args.Exception);
                    args.Handled = true;
                    try
                    {
                        vm.StatusBanner = args.Exception is OperationCanceledException
                            ? LocalizationService.Instance["Status.Cancelled"]
                            : LocalizationService.Instance.F("Status.UiHandledError", args.Exception.Message);
                    }
                    catch { }
                };
            }

            if (Program.IsSmokeTest)
            {
                vm.SuppressAutoSave = true;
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

                            // 3. Load in-memory test fixture (zero demo files!), edit PRD fields, and re-cycle all stages
                            vm.LoadInMemorySmokeFixture();
                            if (vm.AllSegments.Count == 0 || vm.SelectedSegment is null)
                                throw new InvalidOperationException("In-memory smoke fixture failed to populate segments.");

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

                            // 4. Verify Light Mode & Dark Mode Pro Overlays (Settings, X-Ray, Face Library, Setlist)
                            vm.SetlistInputText = "1, IVE, HEYA, stage";
                            foreach (var isLightRun in new[] { false, true })
                            {
                                if (isLightRun)
                                    vm.ToggleThemeCommand.Execute(null);

                                vm.CurrentStage = WorkspaceStage.Cut;
                                await Task.Delay(70);
                                vm.ShowSettingsOverlay = true;
                                await Task.Delay(70);
                                vm.ShowSettingsOverlay = false;

                                vm.OpenXRayCommand.Execute(null);
                                await Task.Delay(70);
                                vm.CloseXRayCommand.Execute(null);

                                vm.ShowFaceLibraryOverlay = true;
                                await Task.Delay(70);
                                vm.CloseFaceLibraryCommand.Execute(null);

                                vm.ShowSetlistOverlay = true;
                                await Task.Delay(70);
                                vm.CloseSetlistCommand.Execute(null);

                                vm.CurrentStage = WorkspaceStage.OutputSetup;
                                await Task.Delay(70);
                            }
                            if (!string.Equals(vm.SelectedAudioCodec, "copy", StringComparison.OrdinalIgnoreCase))
                                throw new InvalidOperationException($"Expected default audio codec 'copy', got '{vm.SelectedAudioCodec}'.");

                            Console.WriteLine($"AUTOCUT_SMOKE_OK edition={vm.Edition.BadgeText} segments={vm.AllSegments.Count} event={vm.EventName} date={vm.BroadcastDate} container={vm.ResolvedContainerExt} audio={vm.SelectedAudioCodec} zh={zh}");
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
                    vm.TryRestoreAutoSaveOnStartup();
                    _ = vm.CheckEnvironmentAsync();
                };
            }
        }

        base.OnFrameworkInitializationCompleted();
    }
}
