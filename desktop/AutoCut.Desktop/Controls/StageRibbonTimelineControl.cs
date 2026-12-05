using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Styling;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// AutoCut's Unified Stage-Ribbon Timeline with playhead-centered zoom, trackpad/wheel panning,
/// direct boundary edge-drag trimming, and kept-vs-skipped semantic visualization.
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

    public static readonly StyledProperty<IReadOnlySet<string>?> SelectedExportIdsProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, IReadOnlySet<string>?>(nameof(SelectedExportIds));

    public static readonly StyledProperty<double> ZoomLevelProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, double>(nameof(ZoomLevel), 1.0);

    public static readonly StyledProperty<IReadOnlyList<double>?> EvidenceTicksSecondsProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, IReadOnlyList<double>?>(nameof(EvidenceTicksSeconds));

    // Cached static brushes for both Dark and Light themes (zero per-frame allocations)
    private static readonly SolidColorBrush DarkBgBrush = new(Color.Parse("#0E1118"));
    private static readonly SolidColorBrush DarkRulerBgBrush = new(Color.Parse("#131720"));
    private static readonly SolidColorBrush DarkWaveBgBrush = new(Color.Parse("#10141D"));
    private static readonly SolidColorBrush DarkRulerTextBrush = new(Color.Parse("#7F8CA3"));
    private static readonly Pen DarkGridPen = new(new SolidColorBrush(Color.Parse("#1E2432")), 1);
    private static readonly Pen DarkSelectedPen = new(Brushes.White, 1.8);

    private static readonly SolidColorBrush LightBgBrush = new(Color.Parse("#F5F6F8"));
    private static readonly SolidColorBrush LightRulerBgBrush = new(Color.Parse("#FAFBFC"));
    private static readonly SolidColorBrush LightWaveBgBrush = new(Color.Parse("#FFFFFF"));
    private static readonly SolidColorBrush LightRulerTextBrush = new(Color.Parse("#475569"));
    private static readonly SolidColorBrush LightLabelTextBrush = new(Color.Parse("#0F172A"));
    private static readonly Pen LightGridPen = new(new SolidColorBrush(Color.Parse("#E5E7EB")), 1);
    private static readonly Pen LightSelectedPen = new(new SolidColorBrush(Color.Parse("#0F172A")), 1.8);

    private static readonly SolidColorBrush DarkWaveBrush = new(Color.Parse("#64748B"), 0.85);
    private static readonly SolidColorBrush LightWaveBrush = new(Color.Parse("#475569"), 0.72);
    private static readonly SolidColorBrush EvidenceBrush = new(Color.Parse("#E5A00D"), 0.90);
    private static readonly SolidColorBrush ChapterBrush = new(Color.Parse("#E0F2FE"), 0.85);
    private static readonly SolidColorBrush PlayheadBrush = new(Color.Parse("#EF4444"));
    private static readonly SolidColorBrush PlayheadGlowBrush = new(Color.Parse("#EF4444"), 0.24);
    private static readonly SolidColorBrush ScrollThumbBrush = new(Color.Parse("#64748B"), 0.55);
    private static readonly Pen PlayheadGlowPen = new(PlayheadGlowBrush, 4.5);
    private static readonly Pen PlayheadPen = new(PlayheadBrush, 1.8);
    private static readonly Typeface MonoType = new(FontFamily.Default, FontStyle.Normal, FontWeight.Medium);
    private static readonly Typeface SansBoldType = new(FontFamily.Default, FontStyle.Normal, FontWeight.SemiBold);
    private static readonly Cursor ResizeWestEastCursor = new(StandardCursorType.SizeWestEast);

    private enum DragMode { None, Scrub, TrimStart, TrimEnd }

    private DragMode _dragMode;
    private DragMode _hoveredEdge;
    private string? _trimSegmentId;
    private string? _hoveredSegmentId;
    private double _viewStartRatio;
    private bool _suppressPanFollow;

    public StageRibbonTimelineControl()
    {
        ActualThemeVariantChanged += (_, _) => InvalidateVisual();
    }

    static StageRibbonTimelineControl()
    {
        AffectsRender<StageRibbonTimelineControl>(
            SegmentsProperty, WaveformPeaksProperty, FrameCountProperty,
            DurationSecondsProperty, CurrentFrameProperty, SelectedSegmentIdProperty,
            SelectedExportIdsProperty, ZoomLevelProperty, EvidenceTicksSecondsProperty);

        ZoomLevelProperty.Changed.AddClassHandler<StageRibbonTimelineControl>((c, _) => c.OnZoomOrPlayheadChanged(keepAnchor: false));
        CurrentFrameProperty.Changed.AddClassHandler<StageRibbonTimelineControl>((c, _) => c.EnsurePlayheadVisible());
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

    public IReadOnlySet<string>? SelectedExportIds
    {
        get => GetValue(SelectedExportIdsProperty);
        set => SetValue(SelectedExportIdsProperty, value);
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
    /// <summary>Args: (segmentId, isStartEdge, targetFrame, isCommit)</summary>
    public event Action<string, bool, int, bool>? SegmentEdgeTrimRequested;

    private static Color KindColor(string? kind) => (kind ?? "").ToLowerInvariant() switch
    {
        "stage" => Color.Parse("#3B82F6"),
        "encore" => Color.Parse("#10B981"),
        "mc" or "interview" => Color.Parse("#14B8A6"),
        "award" => Color.Parse("#F59E0B"),
        "ad" => Color.Parse("#EF4444"),
        _ => Color.Parse("#64748B")
    };

    private static double SafeDuration(double seconds) =>
        double.IsFinite(seconds) && seconds > 0 ? Math.Min(seconds, 864000.0) : 1.0;

    private double ClampedZoom => double.IsFinite(ZoomLevel) ? Math.Clamp(ZoomLevel, 1.0, 32.0) : 1.0;

    private (double viewStart, double viewEnd, double span) GetVisibleFrameWindow(int totalFrames)
    {
        var spanRatio = 1.0 / ClampedZoom;
        var maxStart = Math.Max(0.0, 1.0 - spanRatio);
        var startRatio = Math.Clamp(_viewStartRatio, 0.0, maxStart);
        var startF = startRatio * totalFrames;
        var spanF = Math.Max(1.0, spanRatio * totalFrames);
        return (startF, startF + spanF, spanF);
    }

    private void OnZoomOrPlayheadChanged(bool keepAnchor)
    {
        if (keepAnchor) return;
        var zoom = ClampedZoom;
        if (zoom <= 1.001)
        {
            _viewStartRatio = 0.0;
            return;
        }
        var totalFrames = Math.Max(1, FrameCount);
        var playRatio = Math.Clamp((double)CurrentFrame / totalFrames, 0.0, 1.0);
        var spanRatio = 1.0 / zoom;
        _viewStartRatio = Math.Clamp(playRatio - spanRatio * 0.5, 0.0, Math.Max(0.0, 1.0 - spanRatio));
    }

    private void EnsurePlayheadVisible()
    {
        if (_suppressPanFollow || _dragMode != DragMode.None) return;
        var zoom = ClampedZoom;
        if (zoom <= 1.001)
        {
            _viewStartRatio = 0.0;
            return;
        }
        var totalFrames = Math.Max(1, FrameCount);
        var playRatio = Math.Clamp((double)CurrentFrame / totalFrames, 0.0, 1.0);
        var spanRatio = 1.0 / zoom;
        if (playRatio < _viewStartRatio + spanRatio * 0.04 || playRatio > _viewStartRatio + spanRatio * 0.96)
        {
            _viewStartRatio = Math.Clamp(playRatio - spanRatio * 0.5, 0.0, Math.Max(0.0, 1.0 - spanRatio));
        }
    }

    private static (double rulerH, double waveTop, double waveH, double ribbonTop, double ribbonH) GetLayout(double h)
    {
        const double rulerH = 20;
        var waveTop = rulerH + 3;
        var waveH = Math.Max(16, (h - rulerH - 12) * 0.34);
        var ribbonTop = waveTop + waveH + 5;
        var ribbonH = Math.Max(22, h - ribbonTop - 7);
        return (rulerH, waveTop, waveH, ribbonTop, ribbonH);
    }

    private static double FrameToX(double frame, double w, double viewStart, double viewSpan) =>
        (frame - viewStart) / Math.Max(1.0, viewSpan) * w;

    private static int XToFrame(double x, double w, int totalFrames, double viewStart, double viewSpan)
    {
        var ratio = Math.Clamp(x / Math.Max(1.0, w), 0.0, 1.0);
        var frame = (int)Math.Round(viewStart + ratio * viewSpan);
        return Math.Clamp(frame, 0, Math.Max(0, totalFrames - 1));
    }

    public override void Render(DrawingContext ctx)
    {
        base.Render(ctx);
        var w = Bounds.Width;
        var h = Bounds.Height;
        if (!double.IsFinite(w) || !double.IsFinite(h) || w <= 8 || h <= 8)
            return;

        var isLight = ActualThemeVariant == ThemeVariant.Light;
        var bgBrush = isLight ? LightBgBrush : DarkBgBrush;
        var rulerBg = isLight ? LightRulerBgBrush : DarkRulerBgBrush;
        var waveBg = isLight ? LightWaveBgBrush : DarkWaveBgBrush;
        var rulerText = isLight ? LightRulerTextBrush : DarkRulerTextBrush;
        var gridPen = isLight ? LightGridPen : DarkGridPen;
        var waveBrush = isLight ? LightWaveBrush : DarkWaveBrush;
        var selectedPen = isLight ? LightSelectedPen : DarkSelectedPen;

        var totalFrames = Math.Max(1, FrameCount);
        var safeDur = SafeDuration(DurationSeconds);
        var (viewStartF, viewEndF, viewSpanF) = GetVisibleFrameWindow(totalFrames);
        var viewStartSec = viewStartF / totalFrames * safeDur;
        var viewEndSec = viewEndF / totalFrames * safeDur;
        var viewSpanSec = Math.Max(0.1, viewEndSec - viewStartSec);

        ctx.FillRectangle(bgBrush, new Rect(0, 0, w, h));
        var (rulerH, waveTop, waveH, ribbonTop, ribbonH) = GetLayout(h);

        // 1. Time Ruler (zoom-aware)
        ctx.FillRectangle(rulerBg, new Rect(0, 0, w, rulerH));
        var ticks = Math.Clamp((int)(w / 120), 4, 18);
        for (var i = 0; i <= ticks; i++)
        {
            var ratio = (double)i / ticks;
            var x = ratio * w;
            ctx.DrawLine(gridPen, new Point(x, 0), new Point(x, h));
            var sec = Math.Clamp(viewStartSec + ratio * viewSpanSec, 0, safeDur);
            var ts = TimeSpan.FromSeconds(sec);
            var label = viewSpanSec < 90 ? ts.ToString(@"mm\:ss\.f") : ts.ToString(@"hh\:mm\:ss");
            var ft = new FormattedText(label, CultureInfo.InvariantCulture, FlowDirection.LeftToRight,
                MonoType, 10, rulerText);
            ctx.DrawText(ft, new Point(Math.Max(2, Math.Min(x + 4, w - 58)), 3));
        }

        // 2. Audio Waveform Lane (zoom-aware slice)
        ctx.FillRectangle(waveBg, new Rect(0, waveTop, w, waveH));
        var peaks = WaveformPeaks;
        if (peaks is { Length: > 0 })
        {
            var midY = waveTop + waveH / 2.0;
            var startIdx = Math.Clamp((int)Math.Floor(viewStartF / totalFrames * peaks.Length), 0, peaks.Length - 1);
            var endIdx = Math.Clamp((int)Math.Ceiling(viewEndF / totalFrames * peaks.Length), startIdx + 1, peaks.Length);
            var visCount = Math.Max(1, endIdx - startIdx);
            var step = Math.Max(1, visCount / Math.Max(1, (int)(w / 2.5)));
            var barW = Math.Max(1.4, w / (visCount / (double)step) * 0.72);
            for (var i = startIdx; i < endIdx; i += step)
            {
                var peak = double.IsFinite(peaks[i]) ? Math.Clamp(peaks[i], 0.0, 1.0) : 0.0;
                var framePos = (double)i / peaks.Length * totalFrames;
                var x = FrameToX(framePos, w, viewStartF, viewSpanF);
                var amp = peak * (waveH * 0.45);
                ctx.FillRectangle(waveBrush, new Rect(x, midY - amp, barW, Math.Max(1.0, amp * 2)));
            }
        }

        // 3. AI Evidence Ticks
        if (EvidenceTicksSeconds is { Count: > 0 } && safeDur > 0)
        {
            foreach (var sec in EvidenceTicksSeconds)
            {
                if (!double.IsFinite(sec)) continue;
                var secFrame = sec / safeDur * totalFrames;
                if (secFrame < viewStartF || secFrame > viewEndF) continue;
                var x = FrameToX(secFrame, w, viewStartF, viewSpanF);
                ctx.FillRectangle(EvidenceBrush, new Rect(Math.Max(0, x - 1), waveTop, 2, 6));
            }
        }

        // 4. Segment & Chapter Ribbons
        if (Segments is { Count: > 0 })
        {
            var exportIds = SelectedExportIds;
            foreach (var seg in Segments)
            {
                if (seg is null) continue;
                if (seg.EndFrame < viewStartF || seg.StartFrame > viewEndF) continue;

                var x1 = Math.Clamp(FrameToX(seg.StartFrame, w, viewStartF, viewSpanF), 0, w);
                var x2 = Math.Clamp(FrameToX(seg.EndFrame, w, viewStartF, viewSpanF), 0, w);
                var segW = Math.Max(2, x2 - x1);
                var baseColor = KindColor(seg.Kind);
                var isSelected = string.Equals(seg.Id, SelectedSegmentId, StringComparison.Ordinal);
                var isHovered = string.Equals(seg.Id, _hoveredSegmentId, StringComparison.Ordinal);
                var isKept = exportIds is not null
                    ? exportIds.Contains(seg.Id ?? "")
                    : seg.Kind is not ("unclassified" or "ad");

                var fillOpacity = isLight
                    ? (!isKept ? 0.11 : (isSelected ? 0.36 : (isHovered ? 0.31 : 0.24)))
                    : (!isKept ? 0.24 : (isSelected ? 0.92 : (isHovered ? 0.82 : 0.70)));
                var fill = new SolidColorBrush(baseColor, fillOpacity);
                var rect = new Rect(x1 + 0.5, ribbonTop, Math.Max(1, segW - 1), ribbonH);
                ctx.FillRectangle(fill, rect, 4);

                // Left semantic color stripe (dimmed if skipped, bright if kept)
                if (segW >= 6)
                {
                    var stripeBrush = new SolidColorBrush(baseColor, isKept ? 1.0 : 0.45);
                    ctx.FillRectangle(stripeBrush, new Rect(x1 + 0.5, ribbonTop + 2, 3, Math.Max(4, ribbonH - 4)), 1.5f);
                }

                if (isLight && !isSelected)
                    ctx.DrawRectangle(null, new Pen(new SolidColorBrush(baseColor, isKept ? 0.50 : 0.25), 1), rect, 4, 4);
                else if (isHovered && !isSelected)
                    ctx.DrawRectangle(null, new Pen(new SolidColorBrush(Colors.White, 0.35), 1), rect, 4, 4);
                if (isSelected)
                {
                    ctx.DrawRectangle(null, selectedPen, rect, 4, 4);
                    // Direct trim grip hints on left/right borders when wide enough (glow when hovered)
                    if (segW >= 18)
                    {
                        IBrush gripBrush = isLight ? LightLabelTextBrush : Brushes.White;
                        var activeGlow = new SolidColorBrush(Color.Parse("#60A5FA"));
                        if (seg.StartFrame > 0 && seg.StartFrame >= viewStartF)
                        {
                            var activeStart = _dragMode == DragMode.TrimStart || _hoveredEdge == DragMode.TrimStart;
                            ctx.FillRectangle(activeStart ? activeGlow : gripBrush,
                                new Rect(x1 + 2, ribbonTop + ribbonH * 0.24, activeStart ? 3.5 : 2, ribbonH * 0.52), 1);
                        }
                        if (seg.EndFrame < totalFrames && seg.EndFrame <= viewEndF)
                        {
                            var activeEnd = _dragMode == DragMode.TrimEnd || _hoveredEdge == DragMode.TrimEnd;
                            ctx.FillRectangle(activeEnd ? activeGlow : gripBrush,
                                new Rect(x2 - (activeEnd ? 5.5 : 4), ribbonTop + ribbonH * 0.24, activeEnd ? 3.5 : 2, ribbonH * 0.52), 1);
                        }
                    }
                }

                if (seg.Chapters is { Count: > 0 })
                {
                    foreach (var ch in seg.Chapters)
                    {
                        if (ch is null) continue;
                        if (ch.EndFrame < viewStartF || ch.StartFrame > viewEndF) continue;
                        var cx1 = Math.Clamp(FrameToX(ch.StartFrame, w, viewStartF, viewSpanF), 0, w);
                        var cx2 = Math.Clamp(FrameToX(ch.EndFrame, w, viewStartF, viewSpanF), 0, w);
                        ctx.FillRectangle(ChapterBrush, new Rect(cx1 + 1, ribbonTop + ribbonH - 6, Math.Max(2, cx2 - cx1 - 2), 4), 2);
                    }
                }

                if (segW >= 50)
                {
                    var text = seg.DisplayTitle ?? seg.Id ?? "";
                    if (text.Length > 26)
                        text = text[..25] + "…";
                    var textBrush = isLight
                        ? new SolidColorBrush(Color.Parse("#0F172A"), isKept ? 1.0 : 0.55)
                        : new SolidColorBrush(Colors.White, isKept ? 1.0 : 0.62);
                    var ft = new FormattedText(text, CultureInfo.CurrentCulture, FlowDirection.LeftToRight,
                        SansBoldType, 11, textBrush);
                    ctx.DrawText(ft, new Point(x1 + 8, ribbonTop + 6));
                }
            }
        }

        // 5. Broadcast Playhead with soft glow halo
        if (CurrentFrame >= viewStartF - 2 && CurrentFrame <= viewEndF + 2)
        {
            var playX = Math.Clamp(FrameToX(CurrentFrame, w, viewStartF, viewSpanF), 0, w);
            ctx.DrawLine(PlayheadGlowPen, new Point(playX, 0), new Point(playX, h));
            ctx.DrawLine(PlayheadPen, new Point(playX, 0), new Point(playX, h));
            var head = new PolylineGeometry(
                [new Point(playX - 6.5, 0), new Point(playX + 6.5, 0), new Point(playX, 10)],
                isFilled: true);
            ctx.DrawGeometry(PlayheadBrush, null, head);
        }

        // 6. Subtle Viewport Scroll Thumb when zoomed in
        if (ClampedZoom > 1.01)
        {
            var spanRatio = 1.0 / ClampedZoom;
            var thumbW = Math.Max(18.0, spanRatio * w);
            var thumbX = Math.Clamp(_viewStartRatio * w, 0.0, Math.Max(0.0, w - thumbW));
            ctx.FillRectangle(ScrollThumbBrush, new Rect(thumbX, h - 3.5, thumbW, 2.5), 1.2f);
        }
    }

    private DragMode HitTestSelectedEdge(Point pt, int totalFrames, double viewStartF, double viewSpanF)
    {
        if (string.IsNullOrEmpty(SelectedSegmentId) || Segments is null || Bounds.Width <= 8 || Bounds.Height <= 8)
            return DragMode.None;

        var (_, _, _, ribbonTop, ribbonH) = GetLayout(Bounds.Height);
        if (pt.Y < ribbonTop - 3 || pt.Y > ribbonTop + ribbonH + 3)
            return DragMode.None;

        var sel = Segments.FirstOrDefault(s => string.Equals(s.Id, SelectedSegmentId, StringComparison.Ordinal));
        if (sel is null)
            return DragMode.None;

        var x1 = FrameToX(sel.StartFrame, Bounds.Width, viewStartF, viewSpanF);
        var x2 = FrameToX(sel.EndFrame, Bounds.Width, viewStartF, viewSpanF);
        var dStart = sel.StartFrame > 0 ? Math.Abs(pt.X - x1) : double.MaxValue;
        var dEnd = sel.EndFrame < totalFrames ? Math.Abs(pt.X - x2) : double.MaxValue;
        var minD = Math.Min(dStart, dEnd);
        if (minD > 7.0)
            return DragMode.None;

        return dStart <= dEnd ? DragMode.TrimStart : DragMode.TrimEnd;
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (FrameCount <= 0 || Bounds.Width <= 1) return;

        var pt = e.GetPosition(this);
        var totalFrames = Math.Max(1, FrameCount);
        var (viewStartF, _, viewSpanF) = GetVisibleFrameWindow(totalFrames);
        var edgeMode = HitTestSelectedEdge(pt, totalFrames, viewStartF, viewSpanF);

        _dragMode = edgeMode != DragMode.None ? edgeMode : DragMode.Scrub;
        _trimSegmentId = edgeMode != DragMode.None ? SelectedSegmentId : null;
        e.Pointer.Capture(this);

        if (_dragMode == DragMode.Scrub)
            HandlePointerPosition(pt, selectSegment: true);
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        var pt = e.GetPosition(this);
        var totalFrames = Math.Max(1, FrameCount);
        var (viewStartF, _, viewSpanF) = GetVisibleFrameWindow(totalFrames);

        if (_dragMode == DragMode.Scrub)
        {
            HandlePointerPosition(pt, selectSegment: false);
            return;
        }
        if (_dragMode is DragMode.TrimStart or DragMode.TrimEnd && !string.IsNullOrEmpty(_trimSegmentId))
        {
            var frame = XToFrame(pt.X, Bounds.Width, totalFrames, viewStartF, viewSpanF);
            SegmentEdgeTrimRequested?.Invoke(_trimSegmentId, _dragMode == DragMode.TrimStart, frame, false);
            return;
        }

        var hoverEdge = HitTestSelectedEdge(pt, totalFrames, viewStartF, viewSpanF);
        Cursor = hoverEdge != DragMode.None ? ResizeWestEastCursor : Cursor.Default;

        string? hoveredSeg = null;
        if (Segments is { Count: > 0 } && Bounds.Width > 1)
        {
            var hoverFrame = XToFrame(pt.X, Bounds.Width, totalFrames, viewStartF, viewSpanF);
            hoveredSeg = Segments.FirstOrDefault(s => hoverFrame >= s.StartFrame && hoverFrame < s.EndFrame)?.Id;
        }
        if (hoverEdge != _hoveredEdge || !string.Equals(hoveredSeg, _hoveredSegmentId, StringComparison.Ordinal))
        {
            _hoveredEdge = hoverEdge;
            _hoveredSegmentId = hoveredSeg;
            InvalidateVisual();
        }
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        if (_hoveredSegmentId is not null || _hoveredEdge != DragMode.None)
        {
            _hoveredSegmentId = null;
            _hoveredEdge = DragMode.None;
            InvalidateVisual();
        }
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_dragMode == DragMode.None) return;

        if (_dragMode is DragMode.TrimStart or DragMode.TrimEnd && !string.IsNullOrEmpty(_trimSegmentId))
        {
            var totalFrames = Math.Max(1, FrameCount);
            var (viewStartF, _, viewSpanF) = GetVisibleFrameWindow(totalFrames);
            var frame = XToFrame(e.GetPosition(this).X, Bounds.Width, totalFrames, viewStartF, viewSpanF);
            SegmentEdgeTrimRequested?.Invoke(_trimSegmentId, _dragMode == DragMode.TrimStart, frame, true);
        }

        _dragMode = DragMode.None;
        _trimSegmentId = null;
        e.Pointer.Capture(null);
        Cursor = Cursor.Default;
    }

    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        base.OnPointerWheelChanged(e);
        if (Bounds.Width <= 1) return;

        // Horizontal wheel or Shift+Wheel pans horizontally while zoomed in
        if (Math.Abs(e.Delta.X) > 0.01 || e.KeyModifiers.HasFlag(KeyModifiers.Shift))
        {
            if (ClampedZoom <= 1.01) return;
            var spanRatio = 1.0 / ClampedZoom;
            var rawDelta = Math.Abs(e.Delta.X) > 0.01 ? e.Delta.X : e.Delta.Y;
            _viewStartRatio = Math.Clamp(_viewStartRatio - rawDelta * spanRatio * 0.12, 0.0, Math.Max(0.0, 1.0 - spanRatio));
            InvalidateVisual();
            e.Handled = true;
            return;
        }

        // Smooth cursor-anchored zooming
        var oldZoom = ClampedZoom;
        var factor = e.Delta.Y > 0 ? 1.18 : 1.0 / 1.18;
        var newZoom = Math.Clamp(oldZoom * factor, 1.0, 32.0);
        var mouseRatio = Math.Clamp(e.GetPosition(this).X / Bounds.Width, 0.0, 1.0);
        var oldSpan = 1.0 / oldZoom;
        var anchorRatio = _viewStartRatio + mouseRatio * oldSpan;
        var newSpan = 1.0 / newZoom;
        _viewStartRatio = newZoom <= 1.001
            ? 0.0
            : Math.Clamp(anchorRatio - mouseRatio * newSpan, 0.0, Math.Max(0.0, 1.0 - newSpan));

        _suppressPanFollow = true;
        try
        {
            ZoomLevel = newZoom;
        }
        finally
        {
            _suppressPanFollow = false;
        }
        InvalidateVisual();
        e.Handled = true;
    }

    private void HandlePointerPosition(Point pt, bool selectSegment)
    {
        if (Bounds.Width <= 1 || FrameCount <= 0)
            return;
        var totalFrames = Math.Max(1, FrameCount);
        var (viewStartF, _, viewSpanF) = GetVisibleFrameWindow(totalFrames);
        var frame = XToFrame(pt.X, Bounds.Width, totalFrames, viewStartF, viewSpanF);

        _suppressPanFollow = true;
        try
        {
            CurrentFrame = frame;
        }
        finally
        {
            _suppressPanFollow = false;
        }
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
