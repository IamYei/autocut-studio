using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// TMPGEnc MPEG Smart Renderer inspired visual render analyzer bar with static cached resources.
/// </summary>
public sealed class RenderAnalyzerBarControl : Control
{
    public static readonly StyledProperty<IReadOnlyList<VideoRangeSpan>?> RangesProperty =
        AvaloniaProperty.Register<RenderAnalyzerBarControl, IReadOnlyList<VideoRangeSpan>?>(nameof(Ranges));

    private static readonly SolidColorBrush BgBrush = new(Color.Parse("#141925"));
    private static readonly SolidColorBrush CopyBrush = new(Color.Parse("#22C55E"), 0.88);
    private static readonly SolidColorBrush EncodeBrush = new(Color.Parse("#38BDF8"), 0.88);
    private static readonly Typeface LabelType = new(FontFamily.Default, FontStyle.Normal, FontWeight.SemiBold);

    static RenderAnalyzerBarControl()
    {
        AffectsRender<RenderAnalyzerBarControl>(RangesProperty);
    }

    public IReadOnlyList<VideoRangeSpan>? Ranges
    {
        get => GetValue(RangesProperty);
        set => SetValue(RangesProperty, value);
    }

    public event Action<int>? FrameClicked;

    public override void Render(DrawingContext ctx)
    {
        base.Render(ctx);
        var w = Bounds.Width;
        var h = Bounds.Height;
        if (!double.IsFinite(w) || !double.IsFinite(h) || w <= 4 || h <= 4)
            return;

        ctx.FillRectangle(BgBrush, new Rect(0, 0, w, h), 6);
        var spans = Ranges;
        if (spans is null || spans.Count == 0)
            return;

        var minF = spans.Min(s => s.StartFrame);
        var maxF = spans.Max(s => s.EndFrame);
        var total = Math.Max(1, maxF - minF);

        foreach (var span in spans)
        {
            var x1 = (double)(span.StartFrame - minF) / total * w;
            var x2 = (double)(span.EndFrame - minF) / total * w;
            var segW = Math.Max(4, x2 - x1);
            var isCopy = string.Equals(span.Action, "copy", StringComparison.OrdinalIgnoreCase);
            ctx.FillRectangle(isCopy ? CopyBrush : EncodeBrush, new Rect(x1 + 1, 2, Math.Max(2, segW - 2), h - 4), 4);

            if (segW >= 68)
            {
                var label = isCopy
                    ? $"COPY ({span.EndFrame - span.StartFrame}f)"
                    : $"ENCODE ({span.EndFrame - span.StartFrame}f)";
                var ft = new FormattedText(label, CultureInfo.InvariantCulture, FlowDirection.LeftToRight,
                    LabelType, 10.5, Brushes.White);
                ctx.DrawText(ft, new Point(x1 + 8, (h - ft.Height) / 2.0));
            }
        }
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        var spans = Ranges;
        if (spans is null || spans.Count == 0 || Bounds.Width <= 1)
            return;
        var minF = spans.Min(s => s.StartFrame);
        var maxF = spans.Max(s => s.EndFrame);
        var ratio = Math.Clamp(e.GetPosition(this).X / Bounds.Width, 0, 1);
        var frame = minF + (int)Math.Round(ratio * Math.Max(1, maxF - minF));
        FrameClicked?.Invoke(frame);
    }
}
