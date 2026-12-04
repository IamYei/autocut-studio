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
                    Dispatcher.UIThread.Post(() =>
                    {
                        try
                        {
                            // Verify i18n catalogs actually loaded in NativeAOT
                            var zh = LocalizationService.Instance["Stage.Source"];
                            if (zh == "Stage.Source")
                                throw new InvalidOperationException("Localization catalogs failed to load from embedded resources.");

                            // Exercise demo load & all 4 stages
                            vm.LoadDemoProjectCommand.Execute(null);
                            foreach (var stage in Enum.GetValues<WorkspaceStage>())
                                vm.CurrentStage = stage;

                            Console.WriteLine($"AUTOCUT_SMOKE_OK edition={vm.Edition.BadgeText} segments={vm.AllSegments.Count} zh={zh}");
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
        }

        base.OnFrameworkInitializationCompleted();
    }
}
