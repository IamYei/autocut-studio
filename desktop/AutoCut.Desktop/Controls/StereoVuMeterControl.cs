using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.Styling;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// Theme-aware studio vertical mono/dual-bar LED level meter with zero per-frame brush allocations.
/// </summary>
public sealed class StereoVuMeterControl : Control
{
    public static readonly StyledProperty<double> LevelProperty =
        AvaloniaProperty.Register<StereoVuMeterControl, double>(nameof(Level), 0.0);

    private static readonly SolidColorBrush DarkTrackBg = new(Color.Parse("#0E0E11"));
    private static readonly SolidColorBrush DarkDimLed = new(Color.Parse("#1E1E24"));
    private static readonly SolidColorBrush LightTrackBg = new(Color.Parse("#E9ECF1"));
    private static readonly SolidColorBrush LightDimLed = new(Color.Parse("#D5DAE3"));
    private static readonly SolidColorBrush GreenLed = new(Color.Parse("#22C55E"));
    private static readonly SolidColorBrush AmberLed = new(Color.Parse("#F59E0B"));
    private static readonly SolidColorBrush RedLed = new(Color.Parse("#EF4444"));

    static StereoVuMeterControl()
    {
        AffectsRender<StereoVuMeterControl>(LevelProperty);
    }

    public StereoVuMeterControl()
    {
        ActualThemeVariantChanged += (_, _) => InvalidateVisual();
    }

    public double Level
    {
        get => GetValue(LevelProperty);
        set => SetValue(LevelProperty, value);
    }

    public override void Render(DrawingContext ctx)
    {
        base.Render(ctx);
        var w = Bounds.Width;
        var h = Bounds.Height;
        if (!double.IsFinite(w) || !double.IsFinite(h) || w < 6 || h < 20)
            return;

        var isLight = ActualThemeVariant == ThemeVariant.Light;
        ctx.FillRectangle(isLight ? LightTrackBg : DarkTrackBg, new Rect(0, 0, w, h), 3);

        var level = double.IsFinite(Level) ? Math.Clamp(Level, 0.0, 1.0) : 0.0;
        var dimBrush = isLight ? LightDimLed : DarkDimLed;

        const int segments = 32;
        const double pad = 2.0;
        var innerH = h - pad * 2;
        var stepH = innerH / segments;
        var ledH = Math.Max(1.5, stepH - 1.5);
        var colW = Math.Max(2, (w - pad * 2 - 2) / 2.0);
        var leftX = pad;
        var rightX = pad + colW + 2;

        for (var i = 0; i < segments; i++)
        {
            var ratio = (i + 1.0) / segments;
            var y = h - pad - (i + 1) * stepH + 0.75;
            var activeBrush = ratio > 0.88 ? RedLed : (ratio > 0.70 ? AmberLed : GreenLed);
            var barBrush = level >= ratio ? activeBrush : dimBrush;

            ctx.FillRectangle(barBrush, new Rect(leftX, y, colW, ledH), 1);
            ctx.FillRectangle(barBrush, new Rect(rightX, y, colW, ledH), 1);
        }
    }
}
