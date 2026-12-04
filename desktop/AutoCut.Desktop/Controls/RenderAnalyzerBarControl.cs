using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// TMPGEnc MPEG Smart Renderer inspired visual render analyzer bar:
/// visualizes Head Re-encode (Sky), Interior Smart Copy (Emerald), and Tail Re-encode (Sky).
/// </summary>
public sealed class RenderAnalyzerBarControl : Control
{
    public static readonly StyledProperty<IReadOnlyList<VideoRangeSpan>?> RangesProperty =
        AvaloniaProperty.Register<RenderAnalyzerBarControl, IReadOnlyList<VideoRangeSpan>?>(nameof(Ranges));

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
        if (w <= 4 || h <= 4)
            return;

        ctx.FillRectangle(new SolidColorBrush(Color.Parse("#141925")), new Rect(0, 0, w, h), 6);
        var spans = Ranges;
        if (spans is null || spans.Count == 0)
            return;

        var minF = spans.Min(s => s.StartFrame);
        var maxF = spans.Max(s => s.EndFrame);
        var total = Math.Max(1, maxF - minF);
        var font = new Typeface("JetBrains Mono, SF Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);

        foreach (var span in spans)
        {
            var x1 = (double)(span.StartFrame - minF) / total * w;
            var x2 = (double)(span.EndFrame - minF) / total * w;
            var segW = Math.Max(4, x2 - x1);
            var isCopy = string.Equals(span.Action, "copy", StringComparison.OrdinalIgnoreCase);
            var color = isCopy ? Color.Parse("#22C55E") : Color.Parse("#38BDF8");
            ctx.FillRectangle(new SolidColorBrush(color, 0.88), new Rect(x1 + 1, 2, Math.Max(2, segW - 2), h - 4), 4);

            if (segW >= 68)
            {
                var label = isCopy
                    ? $"SMART COPY ({span.EndFrame - span.StartFrame}f)"
                    : $"ENCODE ({span.EndFrame - span.StartFrame}f)";
                var ft = new FormattedText(label, CultureInfo.InvariantCulture, FlowDirection.LeftToRight,
                    font, 10.5, Brushes.White);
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
