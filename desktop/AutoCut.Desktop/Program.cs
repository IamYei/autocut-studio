using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Threading;
using AutoCut.Core.Models;
using AutoCut.Desktop.Localization;
using AutoCut.Desktop.ViewModels;
using AutoCut.Desktop.Views;

namespace AutoCut.Desktop;

internal static class Program
{
    internal static bool IsSmokeTest { get; private set; }

    [STAThread]
    public static int Main(string[] args)
    {
        IsSmokeTest = args.Any(a => string.Equals(a, "--smoke-test", StringComparison.OrdinalIgnoreCase));
        TaskScheduler.UnobservedTaskException += (_, ev) =>
        {
            WriteCrashLog("UnobservedTaskException", ev.Exception);
            ev.SetObserved();
        };
        try
        {
            return BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        }
        catch (Exception ex)
        {
            WriteCrashLog("Fatal startup error", ex);
            return 1;
        }
    }

    internal static void WriteCrashLog(string context, Exception ex)
    {
        var report = $"[{DateTime.UtcNow:O}] AutoCut Studio ({context}):\n{ex}\n";
        try { Console.Error.WriteLine(report); } catch { }
        try
        {
            var logPath = Path.Combine(Path.GetTempPath(), "autocut-studio-crash.log");
            File.AppendAllText(logPath, report + "\n");
        }
        catch { }
    }

    public static AppBuilder BuildAvaloniaApp() =>
        AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}
