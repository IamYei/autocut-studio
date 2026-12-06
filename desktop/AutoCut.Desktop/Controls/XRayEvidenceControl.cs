using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Styling;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// Custom multi-track Pro NLE X-Ray telemetry canvas visualizing music, speech, scene classification,
/// watermark drops, and face hits across the active video timeline.
/// </summary>
public sealed class XRayEvidenceControl : Control
{
    public static readonly StyledProperty<IReadOnlyList<XRaySamplePoint>?> SamplesProperty =
        AvaloniaProperty.Register<XRayEvidenceControl, IReadOnlyList<XRaySamplePoint>?>(nameof(Samples));

    public static readonly StyledProperty<double> DurationSecondsProperty =
        AvaloniaProperty.Register<XRayEvidenceControl, double>(nameof(DurationSeconds), 1.0);

    public static readonly StyledProperty<double> SelectedStartSecondsProperty =
        AvaloniaProperty.Register<XRayEvidenceControl, double>(nameof(SelectedStartSeconds), 0.0);

    public static readonly StyledProperty<double> SelectedEndSecondsProperty =
        AvaloniaProperty.Register<XRayEvidenceControl, double>(nameof(SelectedEndSeconds), 0.0);

    public static readonly StyledProperty<double> CurrentSecondsProperty =
        AvaloniaProperty.Register<XRayEvidenceControl, double>(nameof(CurrentSeconds), 0.0);

    private SolidColorBrush _bgBrush = new(Color.Parse("#0E0E12"));
    private SolidColorBrush _laneBgBrush = new(Color.Parse("#141419"));
    private SolidColorBrush _selectionFillBrush = new(Color.Parse("#3B82F6"), 0.16);
    private SolidColorBrush _musicFillBrush = new(Color.Parse("#10B981"), 0.72);
    private SolidColorBrush _speechFillBrush = new(Color.Parse("#F59E0B"), 0.78);
    private SolidColorBrush _watermarkDropBrush = new(Color.Parse("#EF4444"), 0.90);
    private SolidColorBrush _faceHitBrush = new(Color.Parse("#6366F1"), 0.90);
    private SolidColorBrush _sceneStageBrush = new(Color.Parse("#10B981"), 0.45);
    private SolidColorBrush _sceneAwardBrush = new(Color.Parse("#EC4899"), 0.55);
    private SolidColorBrush _sceneMcBrush = new(Color.Parse("#3B82F6"), 0.45);
    private SolidColorBrush _sceneOtherBrush = new(Color.Parse("#6B6B76"), 0.30);
    private Pen _borderPen = new(new SolidColorBrush(Color.Parse("#23232A")), 1);
    private Pen _selectionEdgePen = new(new SolidColorBrush(Color.Parse("#3B82F6")), 1.5);
    private Pen _playheadPen = new(new SolidColorBrush(Color.Parse("#EF4444")), 1.6);
    private ThemeVariant? _cachedTheme;

    static XRayEvidenceControl()
    {
        AffectsRender<XRayEvidenceControl>(
            SamplesProperty, DurationSecondsProperty,
            SelectedStartSecondsProperty, SelectedEndSecondsProperty, CurrentSecondsProperty);
    }

    public XRayEvidenceControl()
    {
        ClipToBounds = true;
        Cursor = new Cursor(StandardCursorType.Hand);
    }

    public IReadOnlyList<XRaySamplePoint>? Samples
    {
        get => GetValue(SamplesProperty);
        set => SetValue(SamplesProperty, value);
    }

    public double DurationSeconds
    {
        get => GetValue(DurationSecondsProperty);
        set => SetValue(DurationSecondsProperty, value);
    }

    public double SelectedStartSeconds
    {
        get => GetValue(SelectedStartSecondsProperty);
        set => SetValue(SelectedStartSecondsProperty, value);
    }

    public double SelectedEndSeconds
    {
        get => GetValue(SelectedEndSecondsProperty);
        set => SetValue(SelectedEndSecondsProperty, value);
    }

    public double CurrentSeconds
    {
        get => GetValue(CurrentSecondsProperty);
        set => SetValue(CurrentSecondsProperty, value);
    }

    public event Action<double>? SeekRequested;

    private void EnsureThemeBrushes()
    {
        var theme = ActualThemeVariant;
        if (_cachedTheme == theme)
            return;
        _cachedTheme = theme;
        var isLight = theme == ThemeVariant.Light;
        _bgBrush = new(Color.Parse(isLight ? "#F6F7FA" : "#0E0E12"));
        _laneBgBrush = new(Color.Parse(isLight ? "#FFFFFF" : "#141419"));
        _borderPen = new(new SolidColorBrush(Color.Parse(isLight ? "#D8DCE4" : "#23232A")), 1);
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (Bounds.Width <= 4 || DurationSeconds <= 0)
            return;
        var x = Math.Clamp(e.GetPosition(this).X, 0, Bounds.Width);
        var sec = (x / Bounds.Width) * DurationSeconds;
        SeekRequested?.Invoke(sec);
        e.Handled = true;
    }

    public override void Render(DrawingContext ctx)
    {
        base.Render(ctx);
        EnsureThemeBrushes();

        var w = Bounds.Width;
        var h = Bounds.Height;
        if (w < 16 || h < 24)
            return;

        ctx.FillRectangle(_bgBrush, new Rect(0, 0, w, h), 6);

        var dur = Math.Max(0.1, DurationSeconds);
        double SecToX(double sec) => Math.Clamp(sec / dur, 0, 1) * w;

        // Three horizontal lanes: Music (0..38%), Speech (40..72%), Scene+Watermark+Faces (74..96%)
        var lane1 = new Rect(1, 4, w - 2, h * 0.34);
        var lane2 = new Rect(1, h * 0.40, w - 2, h * 0.30);
        var lane3 = new Rect(1, h * 0.74, w - 2, h * 0.22);
        ctx.FillRectangle(_laneBgBrush, lane1, 3);
        ctx.FillRectangle(_laneBgBrush, lane2, 3);
        ctx.FillRectangle(_laneBgBrush, lane3, 3);

        var samples = Samples;
        if (samples is { Count: > 0 })
        {
            var barW = Math.Max(2.0, w / Math.Max(24, samples.Count));
            foreach (var pt in samples)
            {
                var x = SecToX(pt.TimeSeconds);
                var mh = Math.Clamp(pt.Music, 0, 1) * lane1.Height;
                if (mh > 0.5)
                    ctx.FillRectangle(_musicFillBrush, new Rect(x, lane1.Bottom - mh, barW, mh));

                var sh = Math.Clamp(pt.Speech, 0, 1) * lane2.Height;
                if (sh > 0.5)
                    ctx.FillRectangle(_speechFillBrush, new Rect(x, lane2.Bottom - sh, barW, sh));

                var sceneBrush = pt.Scene switch
                {
                    "stage" => _sceneStageBrush,
                    "award_board" => _sceneAwardBrush,
                    "mc" or "interview" => _sceneMcBrush,
                    _ => _sceneOtherBrush
                };
                ctx.FillRectangle(sceneBrush, new Rect(x, lane3.Y + 2, barW, Math.Max(4, lane3.Height - 4)));

                if (pt.Watermark is < 0.35)
                    ctx.FillRectangle(_watermarkDropBrush, new Rect(x, lane3.Y, Math.Max(3, barW), 4));

                if (pt.FaceCount > 0)
                    ctx.FillRectangle(_faceHitBrush, new Rect(x, lane3.Bottom - 4, Math.Max(2.5, barW), 4));
            }
        }

        if (SelectedEndSeconds > SelectedStartSeconds)
        {
            var sx = SecToX(SelectedStartSeconds);
            var ex = SecToX(SelectedEndSeconds);
            var spanRect = new Rect(sx, 0, Math.Max(2, ex - sx), h);
            ctx.FillRectangle(_selectionFillBrush, spanRect);
            ctx.DrawLine(_selectionEdgePen, new Point(sx, 0), new Point(sx, h));
            ctx.DrawLine(_selectionEdgePen, new Point(ex, 0), new Point(ex, h));
        }

        var px = SecToX(CurrentSeconds);
        ctx.DrawLine(_playheadPen, new Point(px, 0), new Point(px, h));
        ctx.DrawRectangle(null, _borderPen, new Rect(0.5, 0.5, w - 1, h - 1), 6, 6);
    }
}
