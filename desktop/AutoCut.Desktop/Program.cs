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
        try
        {
            return BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        }
        catch (Exception ex)
        {
            var report = $"[{DateTime.UtcNow:O}] AutoCut Studio fatal startup error:\n{ex}\n";
            try { Console.Error.WriteLine(report); } catch { }
            try
            {
                var logPath = Path.Combine(Path.GetTempPath(), "autocut-studio-crash.log");
                File.WriteAllText(logPath, report);
            }
            catch { }
            return 1;
        }
    }

    public static AppBuilder BuildAvaloniaApp() =>
        AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}
