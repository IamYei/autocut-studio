using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// Studio vertical stereo LED VU meter with zero per-frame brush allocations.
/// </summary>
public sealed class StereoVuMeterControl : Control
{
    public static readonly StyledProperty<double> LevelProperty =
        AvaloniaProperty.Register<StereoVuMeterControl, double>(nameof(Level), 0.0);

    private static readonly SolidColorBrush TrackBg = new(Color.Parse("#0C0E14"));
    private static readonly SolidColorBrush DimLed = new(Color.Parse("#1B212E"));
    private static readonly SolidColorBrush GreenLed = new(Color.Parse("#22C55E"));
    private static readonly SolidColorBrush AmberLed = new(Color.Parse("#FFB020"));
    private static readonly SolidColorBrush RedLed = new(Color.Parse("#FF4D6D"));

    static StereoVuMeterControl()
    {
        AffectsRender<StereoVuMeterControl>(LevelProperty);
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
        if (!double.IsFinite(w) || !double.IsFinite(h) || w < 8 || h < 20)
            return;

        ctx.FillRectangle(TrackBg, new Rect(0, 0, w, h), 4);

        var level = double.IsFinite(Level) ? Math.Clamp(Level, 0.0, 1.0) : 0.0;
        var levelR = Math.Clamp(level * 0.94, 0.0, 1.0);

        const int segments = 32;
        const double pad = 3;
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

            ctx.FillRectangle(level >= ratio ? activeBrush : DimLed, new Rect(leftX, y, colW, ledH), 1);
            ctx.FillRectangle(levelR >= ratio ? activeBrush : DimLed, new Rect(rightX, y, colW, ledH), 1);
        }
    }
}
