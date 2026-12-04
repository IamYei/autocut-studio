using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// AutoCut's Unified Stage-Ribbon Timeline with static cached brushes & typefaces
/// for instant first-frame paint and smooth 60fps scrubbing on Windows/macOS/Linux.
/// </summary>
public sealed class StageRibbonTimelineControl : Control
{
    public static readonly StyledProperty<IReadOnlyList<SegmentItem>?> SegmentsProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, IReadOnlyList<SegmentItem>?>(nameof(Segments));

    public static readonly StyledProperty<double[]?> WaveformPeaksProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, double[]?>(nameof(WaveformPeaks));

    public static readonly StyledProperty<int> FrameCountProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, int>(nameof(FrameCount), 1);

    public static readonly StyledProperty<double> DurationSecondsProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, double>(nameof(DurationSeconds), 1.0);

    public static readonly StyledProperty<int> CurrentFrameProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, int>(nameof(CurrentFrame), 0);

    public static readonly StyledProperty<string?> SelectedSegmentIdProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, string?>(nameof(SelectedSegmentId));

    public static readonly StyledProperty<double> ZoomLevelProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, double>(nameof(ZoomLevel), 1.0);

    public static readonly StyledProperty<IReadOnlyList<double>?> EvidenceTicksSecondsProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, IReadOnlyList<double>?>(nameof(EvidenceTicksSeconds));

    // Cached static brushes, pens, and single-family typefaces (avoids DirectWrite font-chain scan stalls!)
    private static readonly SolidColorBrush BgBrush = new(Color.Parse("#0E1118"));
    private static readonly SolidColorBrush RulerBgBrush = new(Color.Parse("#141925"));
    private static readonly SolidColorBrush WaveBgBrush = new(Color.Parse("#111622"));
    private static readonly SolidColorBrush RulerTextBrush = new(Color.Parse("#8A96AC"));
    private static readonly SolidColorBrush WaveBrush = new(Color.Parse("#38BDF8"), 0.72);
    private static readonly SolidColorBrush EvidenceBrush = new(Color.Parse("#FFB020"), 0.85);
    private static readonly SolidColorBrush ChapterBrush = new(Color.Parse("#EDE9FE"), 0.85);
    private static readonly SolidColorBrush PlayheadBrush = new(Color.Parse("#FFB020"));
    private static readonly Pen GridPen = new(new SolidColorBrush(Color.Parse("#1E2534")), 1);
    private static readonly Pen SelectedPen = new(Brushes.White, 1.6);
    private static readonly Pen PlayheadPen = new(PlayheadBrush, 2);
    private static readonly Typeface MonoType = new(FontFamily.Default, FontStyle.Normal, FontWeight.Medium);
    private static readonly Typeface SansBoldType = new(FontFamily.Default, FontStyle.Normal, FontWeight.SemiBold);

    private bool _isDragging;

    static StageRibbonTimelineControl()
    {
        AffectsRender<StageRibbonTimelineControl>(
            SegmentsProperty, WaveformPeaksProperty, FrameCountProperty,
            DurationSecondsProperty, CurrentFrameProperty, SelectedSegmentIdProperty,
            ZoomLevelProperty, EvidenceTicksSecondsProperty);
    }

    public IReadOnlyList<SegmentItem>? Segments
    {
        get => GetValue(SegmentsProperty);
        set => SetValue(SegmentsProperty, value);
    }

    public double[]? WaveformPeaks
    {
        get => GetValue(WaveformPeaksProperty);
        set => SetValue(WaveformPeaksProperty, value);
    }

    public int FrameCount
    {
        get => GetValue(FrameCountProperty);
        set => SetValue(FrameCountProperty, value);
    }

    public double DurationSeconds
    {
        get => GetValue(DurationSecondsProperty);
        set => SetValue(DurationSecondsProperty, value);
    }

    public int CurrentFrame
    {
        get => GetValue(CurrentFrameProperty);
        set => SetValue(CurrentFrameProperty, value);
    }

    public string? SelectedSegmentId
    {
        get => GetValue(SelectedSegmentIdProperty);
        set => SetValue(SelectedSegmentIdProperty, value);
    }

    public double ZoomLevel
    {
        get => GetValue(ZoomLevelProperty);
        set => SetValue(ZoomLevelProperty, value);
    }

    public IReadOnlyList<double>? EvidenceTicksSeconds
    {
        get => GetValue(EvidenceTicksSecondsProperty);
        set => SetValue(EvidenceTicksSecondsProperty, value);
    }

    public event Action<int>? ScrubFrameRequested;
    public event Action<string>? SegmentClicked;

    private static Color KindColor(string? kind) => (kind ?? "").ToLowerInvariant() switch
    {
        "stage" => Color.Parse("#FF4D6D"),
        "encore" => Color.Parse("#22C55E"),
        "mc" => Color.Parse("#38BDF8"),
        "interview" => Color.Parse("#06B6D4"),
        "award" => Color.Parse("#FFB020"),
        "vcr" or "intro" => Color.Parse("#A78BFA"),
        "ad" => Color.Parse("#9F1239"),
        "red_carpet" => Color.Parse("#F97316"),
        _ => Color.Parse("#334155")
    };

    private static double SafeDuration(double seconds) =>
        double.IsFinite(seconds) && seconds > 0 ? Math.Min(seconds, 864000.0) : 1.0;

    public override void Render(DrawingContext ctx)
    {
        base.Render(ctx);
        var w = Bounds.Width;
        var h = Bounds.Height;
        if (!double.IsFinite(w) || !double.IsFinite(h) || w <= 8 || h <= 8)
            return;

        var totalFrames = Math.Max(1, FrameCount);
        var safeDur = SafeDuration(DurationSeconds);
        ctx.FillRectangle(BgBrush, new Rect(0, 0, w, h));

        const double rulerH = 22;
        var waveTop = rulerH + 4;
        var waveH = Math.Max(16, (h - rulerH - 12) * 0.34);
        var ribbonTop = waveTop + waveH + 6;
        var ribbonH = Math.Max(20, h - ribbonTop - 8);

        // 1. Time Ruler
        ctx.FillRectangle(RulerBgBrush, new Rect(0, 0, w, rulerH));
        var ticks = Math.Clamp((int)(w / 120), 4, 18);
        for (var i = 0; i <= ticks; i++)
        {
            var ratio = (double)i / ticks;
            var x = ratio * w;
            ctx.DrawLine(GridPen, new Point(x, 0), new Point(x, h));
            var sec = ratio * safeDur;
            var label = TimeSpan.FromSeconds(sec).ToString(@"hh\:mm\:ss");
            var ft = new FormattedText(label, CultureInfo.InvariantCulture, FlowDirection.LeftToRight,
                MonoType, 10, RulerTextBrush);
            ctx.DrawText(ft, new Point(Math.Max(2, Math.Min(x + 4, w - 58)), 4));
        }

        // 2. Audio Waveform Lane
        ctx.FillRectangle(WaveBgBrush, new Rect(0, waveTop, w, waveH));
        var peaks = WaveformPeaks;
        if (peaks is { Length: > 0 })
        {
            var midY = waveTop + waveH / 2.0;
            var step = Math.Max(1, peaks.Length / Math.Max(1, (int)(w / 2.5)));
            var barW = Math.Max(1.2, w / (peaks.Length / (double)step) * 0.72);
            for (var i = 0; i < peaks.Length; i += step)
            {
                var peak = double.IsFinite(peaks[i]) ? Math.Clamp(peaks[i], 0.0, 1.0) : 0.0;
                var x = (double)i / peaks.Length * w;
                var amp = peak * (waveH * 0.45);
                ctx.FillRectangle(WaveBrush, new Rect(x, midY - amp, barW, Math.Max(1.0, amp * 2)));
            }
        }

        // 3. AI Evidence Ticks
        if (EvidenceTicksSeconds is { Count: > 0 } && safeDur > 0)
        {
            foreach (var sec in EvidenceTicksSeconds)
            {
                if (!double.IsFinite(sec)) continue;
                var x = Math.Clamp(sec / safeDur, 0, 1) * w;
                ctx.FillRectangle(EvidenceBrush, new Rect(Math.Max(0, x - 1), waveTop, 2, 6));
            }
        }

        // 4. Segment & Chapter Ribbons
        if (Segments is { Count: > 0 })
        {
            foreach (var seg in Segments)
            {
                if (seg is null) continue;
                var x1 = Math.Clamp((double)seg.StartFrame / totalFrames, 0, 1) * w;
                var x2 = Math.Clamp((double)seg.EndFrame / totalFrames, 0, 1) * w;
                var segW = Math.Max(2, x2 - x1);
                var baseColor = KindColor(seg.Kind);
                var isSelected = string.Equals(seg.Id, SelectedSegmentId, StringComparison.Ordinal);

                var fill = new SolidColorBrush(baseColor, seg.Kind == "unclassified" ? 0.35 : (isSelected ? 0.92 : 0.68));
                var rect = new Rect(x1 + 0.5, ribbonTop, Math.Max(1, segW - 1), ribbonH);
                ctx.FillRectangle(fill, rect, 4);

                if (isSelected)
                    ctx.DrawRectangle(null, SelectedPen, rect, 4, 4);

                if (seg.Chapters is { Count: > 0 })
                {
                    foreach (var ch in seg.Chapters)
                    {
                        if (ch is null) continue;
                        var cx1 = Math.Clamp((double)ch.StartFrame / totalFrames, 0, 1) * w;
                        var cx2 = Math.Clamp((double)ch.EndFrame / totalFrames, 0, 1) * w;
                        ctx.FillRectangle(ChapterBrush, new Rect(cx1 + 1, ribbonTop + ribbonH - 6, Math.Max(2, cx2 - cx1 - 2), 4), 2);
                    }
                }

                if (segW >= 54)
                {
                    var text = seg.DisplayTitle ?? seg.Id ?? "";
                    if (text.Length > 26)
                        text = text[..25] + "…";
                    var ft = new FormattedText(text, CultureInfo.CurrentCulture, FlowDirection.LeftToRight,
                        SansBoldType, 11, Brushes.White);
                    ctx.DrawText(ft, new Point(x1 + 6, ribbonTop + 6));
                }
            }
        }

        // 5. Broadcast Amber Playhead
        var playX = Math.Clamp((double)CurrentFrame / totalFrames, 0, 1) * w;
        ctx.DrawLine(PlayheadPen, new Point(playX, 0), new Point(playX, h));
        var head = new PolylineGeometry(
            [new Point(playX - 6, 0), new Point(playX + 6, 0), new Point(playX, 9)],
            isFilled: true);
        ctx.DrawGeometry(PlayheadBrush, null, head);
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (FrameCount <= 0) return;
        _isDragging = true;
        e.Pointer.Capture(this);
        HandlePointerPosition(e.GetPosition(this), selectSegment: true);
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (_isDragging)
            HandlePointerPosition(e.GetPosition(this), selectSegment: false);
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_isDragging)
        {
            _isDragging = false;
            e.Pointer.Capture(null);
        }
    }

    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        base.OnPointerWheelChanged(e);
        var factor = e.Delta.Y > 0 ? 1.18 : 1.0 / 1.18;
        ZoomLevel = Math.Clamp(ZoomLevel * factor, 1.0, 16.0);
    }

    private void HandlePointerPosition(Point pt, bool selectSegment)
    {
        if (Bounds.Width <= 1 || FrameCount <= 0)
            return;
        var ratio = Math.Clamp(pt.X / Bounds.Width, 0, 1);
        var frame = Math.Clamp((int)Math.Round(ratio * FrameCount), 0, Math.Max(0, FrameCount - 1));
        CurrentFrame = frame;
        ScrubFrameRequested?.Invoke(frame);

        if (selectSegment && Segments is { Count: > 0 })
        {
            var hit = Segments.FirstOrDefault(s => frame >= s.StartFrame && frame < s.EndFrame);
            if (hit is not null)
            {
                SelectedSegmentId = hit.Id;
                SegmentClicked?.Invoke(hit.Id);
            }
        }
    }
}
