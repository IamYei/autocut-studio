using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Styling;
using AutoCut.Core.Models;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// AutoCut Pro NLE Stage-Ribbon Timeline with cursor-anchored zoom, cached zero-alloc rendering,
/// monospace ruler, keyframe ticks, hover timecode bubble, and direct boundary edge-drag trimming.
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

    public static readonly StyledProperty<IReadOnlyList<double>?> KeyframeSecondsProperty =
        AvaloniaProperty.Register<StageRibbonTimelineControl, IReadOnlyList<double>?>(nameof(KeyframeSeconds));

    private static readonly Cursor ResizeWestEastCursor = new(StandardCursorType.SizeWestEast);

    private readonly Dictionary<(string Text, bool Mono, bool Bold, bool Light, bool Dim), FormattedText> _textCache = new();
    private readonly Dictionary<(string Kind, double Opacity, bool Light), SolidColorBrush> _kindFillCache = new();
    private readonly Dictionary<(string Kind, double Opacity, bool Light), Pen> _kindBorderCache = new();

    private Typeface _monoType = new(FontFamily.Default, FontStyle.Normal, FontWeight.Medium);
    private Typeface _sansBoldType = new(FontFamily.Default, FontStyle.Normal, FontWeight.SemiBold);

    private SolidColorBrush _bgBrush = new(Color.Parse("#0E0E11"));
    private SolidColorBrush _rulerBgBrush = new(Color.Parse("#101013"));
    private SolidColorBrush _waveBgBrush = new(Color.Parse("#121216"));
    private SolidColorBrush _rulerTextBrush = new(Color.Parse("#6B6B76"));
    private SolidColorBrush _waveBrush = new(Color.Parse("#71717A"), 0.80);
    private SolidColorBrush _labelBrush = new(Color.Parse("#EDEDF0"));
    private SolidColorBrush _dimLabelBrush = new(Color.Parse("#EDEDF0"), 0.58);
    private SolidColorBrush _bubbleBgBrush = new(Color.Parse("#1E1E24"), 0.94);
    private SolidColorBrush _evidenceBrush = new(Color.Parse("#F59E0B"), 0.90);
    private SolidColorBrush _keyframeTickBrush = new(Color.Parse("#6B6B76"), 0.55);
    private SolidColorBrush _chapterBrush = new(Color.Parse("#14B8A6"), 0.85);
    private SolidColorBrush _playheadBrush = new(Color.Parse("#EF4444"));
    private SolidColorBrush _activeGripBrush = new(Color.Parse("#3B82F6"));
    private SolidColorBrush _scrollThumbBrush = new(Color.Parse("#71717A"), 0.50);

    private Pen _gridPen = new(new SolidColorBrush(Color.Parse("#23232A")), 1);
    private Pen _selectedPen = new(Brushes.White, 1.8);
    private Pen _hoverBorderPen = new(new SolidColorBrush(Colors.White, 0.35), 1);
    private Pen _hoverCursorPen = new(new SolidColorBrush(Colors.White, 0.22), 1);
    private Pen _playheadGlowPen = new(new SolidColorBrush(Color.Parse("#EF4444"), 0.24), 4.5);
    private Pen _playheadPen = new(new SolidColorBrush(Color.Parse("#EF4444")), 1.8);
    private Pen _bubbleBorderPen = new(new SolidColorBrush(Color.Parse("#34343D")), 1);

    private bool _cacheInitialized;
    private ThemeVariant? _cachedTheme;
    private PolylineGeometry? _cachedPlayheadGeometry;
    private double _cachedPlayheadX = double.NaN;

    private enum DragMode { None, Scrub, TrimStart, TrimEnd }

    private DragMode _dragMode;
    private DragMode _hoveredEdge;
    private string? _trimSegmentId;
    private string? _hoveredSegmentId;
    private double _hoverX = -1;
    private bool _isPointerInside;
    private double _viewStartRatio;
    private bool _suppressPanFollow;

    public StageRibbonTimelineControl()
    {
        ActualThemeVariantChanged += (_, _) =>
        {
            InvalidateResourceCache();
            InvalidateVisual();
        };
    }

    static StageRibbonTimelineControl()
    {
        AffectsRender<StageRibbonTimelineControl>(
            SegmentsProperty, WaveformPeaksProperty, FrameCountProperty,
            DurationSecondsProperty, CurrentFrameProperty, SelectedSegmentIdProperty,
            SelectedExportIdsProperty, ZoomLevelProperty, EvidenceTicksSecondsProperty,
            KeyframeSecondsProperty);

        ZoomLevelProperty.Changed.AddClassHandler<StageRibbonTimelineControl>((c, _) => c.OnZoomChanged());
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

    public IReadOnlyList<double>? KeyframeSeconds
    {
        get => GetValue(KeyframeSecondsProperty);
        set => SetValue(KeyframeSecondsProperty, value);
    }

    public event Action<int>? ScrubFrameRequested;
    public event Action<string>? SegmentClicked;
    public event Action<string>? SegmentDoubleClicked;
    /// <summary>Args: (segmentId, isStartEdge, targetFrame, isCommit)</summary>
    public event Action<string, bool, int, bool>? SegmentEdgeTrimRequested;

    private void InvalidateResourceCache()
    {
        _cacheInitialized = false;
        _textCache.Clear();
        _kindFillCache.Clear();
        _kindBorderCache.Clear();
    }

    private Color LookupColor(string key, Color fallback)
    {
        var app = Application.Current;
        var theme = ActualThemeVariant;
        if (this.TryFindResource(key, theme, out var local) && local is Color c1)
            return c1;
        if (app is not null && app.TryGetResource(key, theme, out var res) && res is Color c2)
            return c2;
        return fallback;
    }

    private void EnsureThemeCache()
    {
        var theme = ActualThemeVariant;
        if (_cacheInitialized && _cachedTheme == theme)
            return;

        _cachedTheme = theme;
        _cacheInitialized = true;
        _textCache.Clear();
        _kindFillCache.Clear();
        _kindBorderCache.Clear();

        var isLight = theme == ThemeVariant.Light;
        var monoFamily = FontFamily.Default;
        var sansFamily = FontFamily.Default;
        if (this.TryFindResource("StudioMonoFont", theme, out var mf) && mf is FontFamily mff)
            monoFamily = mff;
        if (this.TryFindResource("StudioSansFont", theme, out var sf) && sf is FontFamily sff)
            sansFamily = sff;
        _monoType = new Typeface(monoFamily, FontStyle.Normal, FontWeight.Medium);
        _sansBoldType = new Typeface(sansFamily, FontStyle.Normal, FontWeight.SemiBold);

        var bgTrack = LookupColor("BgTrackColor", Color.Parse(isLight ? "#E9ECF1" : "#0E0E11"));
        var bgSubtle = LookupColor("BgSubtleColor", Color.Parse(isLight ? "#F6F7F9" : "#101013"));
        var bgSurface = LookupColor("BgSurfaceColor", Color.Parse(isLight ? "#FFFFFF" : "#16161A"));
        var bgElevated = LookupColor("BgElevatedColor", Color.Parse(isLight ? "#F2F4F7" : "#1E1E24"));
        var borderSubtle = LookupColor("BorderSubtleColor", Color.Parse(isLight ? "#DCE0E7" : "#23232A"));
        var borderStrong = LookupColor("BorderStrongColor", Color.Parse(isLight ? "#C5CBD5" : "#34343D"));
        var textPrimary = LookupColor("TextPrimaryColor", Color.Parse(isLight ? "#111318" : "#EDEDF0"));
        var textSecondary = LookupColor("TextSecondaryColor", Color.Parse(isLight ? "#4B5563" : "#A1A1AA"));
        var textMuted = LookupColor("TextMutedColor", Color.Parse(isLight ? "#8A94A3" : "#6B6B76"));
        var accent = LookupColor("AccentPrimaryColor", Color.Parse(isLight ? "#2563EB" : "#3B82F6"));
        var danger = LookupColor("AccentDangerColor", Color.Parse("#EF4444"));
        var secondary = LookupColor("AccentSecondaryColor", Color.Parse("#F59E0B"));
        var cyan = LookupColor("AccentCyanColor", Color.Parse("#14B8A6"));

        _bgBrush = new SolidColorBrush(bgTrack);
        _rulerBgBrush = new SolidColorBrush(bgSubtle);
        _waveBgBrush = new SolidColorBrush(isLight ? bgSurface : bgTrack);
        _rulerTextBrush = new SolidColorBrush(textMuted);
        _waveBrush = new SolidColorBrush(textSecondary, isLight ? 0.65 : 0.78);
        _labelBrush = new SolidColorBrush(textPrimary);
        _dimLabelBrush = new SolidColorBrush(textPrimary, 0.55);
        _bubbleBgBrush = new SolidColorBrush(bgElevated, 0.94);
        _evidenceBrush = new SolidColorBrush(secondary, 0.90);
        _keyframeTickBrush = new SolidColorBrush(textMuted, 0.55);
        _chapterBrush = new SolidColorBrush(cyan, 0.85);
        _playheadBrush = new SolidColorBrush(danger);
        _activeGripBrush = new SolidColorBrush(accent);
        _scrollThumbBrush = new SolidColorBrush(textMuted, 0.55);

        _gridPen = new Pen(new SolidColorBrush(borderSubtle), 1);
        _selectedPen = new Pen(new SolidColorBrush(textPrimary), 1.8);
        _hoverBorderPen = new Pen(new SolidColorBrush(textPrimary, 0.35), 1);
        _hoverCursorPen = new Pen(new SolidColorBrush(textPrimary, 0.22), 1);
        _playheadGlowPen = new Pen(new SolidColorBrush(danger, 0.24), 4.5);
        _playheadPen = new Pen(_playheadBrush, 1.8);
        _bubbleBorderPen = new Pen(new SolidColorBrush(borderStrong), 1);
    }

    private Color ResolveKindColor(string? kind, bool isLight)
    {
        return (kind ?? "").Trim().ToLowerInvariant() switch
        {
            "stage" => LookupColor("CatStageColor", Color.Parse(isLight ? "#2F6FE8" : "#4F8BFF")),
            "encore" => LookupColor("CatEncoreColor", Color.Parse(isLight ? "#16A34A" : "#22C55E")),
            "mc" or "interview" => LookupColor("CatMcColor", Color.Parse(isLight ? "#0F9488" : "#14B8A6")),
            "award" => LookupColor("CatAwardColor", Color.Parse(isLight ? "#D97706" : "#F59E0B")),
            "vcr" or "intro" => LookupColor("CatVcrColor", Color.Parse(isLight ? "#9333EA" : "#A855F7")),
            "ad" => LookupColor("CatAdColor", Color.Parse(isLight ? "#DC2626" : "#EF4444")),
            _ => LookupColor("CatOtherColor", Color.Parse(isLight ? "#8A94A3" : "#71717A"))
        };
    }

    private SolidColorBrush GetKindFillBrush(string? kind, double opacity, bool isLight)
    {
        var k = (kind ?? "other").Trim().ToLowerInvariant();
        var key = (k, Math.Round(opacity, 2), isLight);
        if (!_kindFillCache.TryGetValue(key, out var brush))
        {
            brush = new SolidColorBrush(ResolveKindColor(k, isLight), opacity);
            _kindFillCache[key] = brush;
        }
        return brush;
    }

    private Pen GetKindBorderPen(string? kind, double opacity, bool isLight)
    {
        var k = (kind ?? "other").Trim().ToLowerInvariant();
        var key = (k, Math.Round(opacity, 2), isLight);
        if (!_kindBorderCache.TryGetValue(key, out var pen))
        {
            pen = new Pen(GetKindFillBrush(k, opacity, isLight), 1);
            _kindBorderCache[key] = pen;
        }
        return pen;
    }

    private FormattedText GetFormattedText(string text, bool mono, bool bold, bool isLight, IBrush brush, bool dim = false)
    {
        var key = (text, mono, bold, isLight, dim);
        if (_textCache.TryGetValue(key, out var cached))
            return cached;

        if (_textCache.Count >= 256)
            _textCache.Clear();

        var ft = new FormattedText(
            text,
            mono ? CultureInfo.InvariantCulture : CultureInfo.CurrentCulture,
            FlowDirection.LeftToRight,
            mono ? _monoType : _sansBoldType,
            mono ? 10 : 11,
            brush);
        _textCache[key] = ft;
        return ft;
    }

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

    private void OnZoomChanged()
    {
        var zoom = ClampedZoom;
        if (zoom <= 1.001)
        {
            _viewStartRatio = 0.0;
            return;
        }
        var spanRatio = 1.0 / zoom;
        if (_suppressPanFollow)
        {
            _viewStartRatio = Math.Clamp(_viewStartRatio, 0.0, Math.Max(0.0, 1.0 - spanRatio));
            return;
        }
        var totalFrames = Math.Max(1, FrameCount);
        var playRatio = Math.Clamp((double)CurrentFrame / totalFrames, 0.0, 1.0);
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
        const double rulerH = 22;
        var waveTop = rulerH + 3;
        var waveH = Math.Max(16, (h - rulerH - 12) * 0.34);
        var ribbonTop = waveTop + waveH + 5;
        var ribbonH = Math.Max(24, h - ribbonTop - 7);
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

        EnsureThemeCache();
        var isLight = ActualThemeVariant == ThemeVariant.Light;
        var totalFrames = Math.Max(1, FrameCount);
        var safeDur = SafeDuration(DurationSeconds);
        var (viewStartF, viewEndF, viewSpanF) = GetVisibleFrameWindow(totalFrames);
        var viewStartSec = viewStartF / totalFrames * safeDur;
        var viewEndSec = viewEndF / totalFrames * safeDur;
        var viewSpanSec = Math.Max(0.1, viewEndSec - viewStartSec);

        ctx.FillRectangle(_bgBrush, new Rect(0, 0, w, h));
        var (rulerH, waveTop, waveH, ribbonTop, ribbonH) = GetLayout(h);

        // 1. Monospace Time Ruler
        ctx.FillRectangle(_rulerBgBrush, new Rect(0, 0, w, rulerH));
        var ticks = Math.Clamp((int)(w / 120), 4, 18);
        for (var i = 0; i <= ticks; i++)
        {
            var ratio = (double)i / ticks;
            var x = ratio * w;
            ctx.DrawLine(_gridPen, new Point(x, 0), new Point(x, h));
            var sec = Math.Clamp(viewStartSec + ratio * viewSpanSec, 0, safeDur);
            var ts = TimeSpan.FromSeconds(sec);
            var label = viewSpanSec < 90 ? ts.ToString(@"mm\:ss\.f") : ts.ToString(@"hh\:mm\:ss");
            var ft = GetFormattedText(label, mono: true, bold: false, isLight, _rulerTextBrush);
            ctx.DrawText(ft, new Point(Math.Max(2, Math.Min(x + 4, w - 58)), 4));
        }

        // Keyframe ticks right under ruler (bounded to avoid clutter when fully zoomed out)
        if (KeyframeSeconds is { Count: > 0 } kfs)
        {
            var visibleKfCount = 0;
            for (var i = 0; i < kfs.Count; i++)
            {
                if (kfs[i] >= viewStartSec && kfs[i] <= viewEndSec)
                    visibleKfCount++;
            }
            if (visibleKfCount > 0 && visibleKfCount < 400)
            {
                for (var i = 0; i < kfs.Count; i++)
                {
                    var kfSec = kfs[i];
                    if (kfSec < viewStartSec || kfSec > viewEndSec) continue;
                    var kfFrame = kfSec / safeDur * totalFrames;
                    var kx = FrameToX(kfFrame, w, viewStartF, viewSpanF);
                    ctx.FillRectangle(_keyframeTickBrush, new Rect(kx, rulerH - 4, 1, 4));
                }
            }
        }

        // 2. Audio Waveform Lane
        ctx.FillRectangle(_waveBgBrush, new Rect(0, waveTop, w, waveH));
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
                ctx.FillRectangle(_waveBrush, new Rect(x, midY - amp, barW, Math.Max(1.0, amp * 2)));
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
                ctx.FillRectangle(_evidenceBrush, new Rect(Math.Max(0, x - 1), waveTop, 2, 6));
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
                var isSelected = string.Equals(seg.Id, SelectedSegmentId, StringComparison.Ordinal);
                var isHovered = string.Equals(seg.Id, _hoveredSegmentId, StringComparison.Ordinal);
                var isKept = exportIds is not null
                    ? exportIds.Contains(seg.Id ?? "")
                    : seg.Kind is not ("unclassified" or "ad");

                var fillOpacity = isLight
                    ? (!isKept ? 0.12 : (isSelected ? 0.34 : (isHovered ? 0.28 : 0.22)))
                    : (!isKept ? 0.22 : (isSelected ? 0.88 : (isHovered ? 0.78 : 0.66)));
                var fill = GetKindFillBrush(seg.Kind, fillOpacity, isLight);
                var rect = new Rect(x1 + 0.5, ribbonTop, Math.Max(1, segW - 1), ribbonH);
                ctx.FillRectangle(fill, rect, 5);

                if (segW >= 6)
                {
                    var stripeBrush = GetKindFillBrush(seg.Kind, isKept ? 1.0 : 0.45, isLight);
                    ctx.FillRectangle(stripeBrush, new Rect(x1 + 0.5, ribbonTop + 2, 3, Math.Max(4, ribbonH - 4)), 1.5f);
                }

                if (isLight && !isSelected)
                    ctx.DrawRectangle(null, GetKindBorderPen(seg.Kind, isKept ? 0.48 : 0.25, isLight), rect, 5, 5);
                else if (isHovered && !isSelected)
                    ctx.DrawRectangle(null, _hoverBorderPen, rect, 5, 5);

                if (isSelected)
                {
                    ctx.DrawRectangle(null, _selectedPen, rect, 5, 5);
                    if (segW >= 18)
                    {
                        if (seg.StartFrame > 0 && seg.StartFrame >= viewStartF)
                        {
                            var activeStart = _dragMode == DragMode.TrimStart || _hoveredEdge == DragMode.TrimStart;
                            ctx.FillRectangle(activeStart ? _activeGripBrush : _labelBrush,
                                new Rect(x1 + 2, ribbonTop + ribbonH * 0.24, activeStart ? 3.5 : 2, ribbonH * 0.52), 1);
                        }
                        if (seg.EndFrame < totalFrames && seg.EndFrame <= viewEndF)
                        {
                            var activeEnd = _dragMode == DragMode.TrimEnd || _hoveredEdge == DragMode.TrimEnd;
                            ctx.FillRectangle(activeEnd ? _activeGripBrush : _labelBrush,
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
                        ctx.FillRectangle(_chapterBrush, new Rect(cx1 + 1, ribbonTop + ribbonH - 6, Math.Max(2, cx2 - cx1 - 2), 4), 2);
                    }
                }

                if (segW >= 54)
                {
                    var text = seg.DisplayTitle ?? seg.Id ?? "";
                    if (isHovered && segW >= 130)
                    {
                        var durText = TimeSpan.FromSeconds(Math.Max(0, seg.EndSeconds - seg.StartSeconds)).ToString(@"mm\:ss");
                        text = $"{text} ({durText})";
                    }
                    if (text.Length > 28)
                        text = text[..27] + "…";
                    var textBrush = isKept ? _labelBrush : _dimLabelBrush;
                    var ft = GetFormattedText(text, mono: false, bold: true, isLight, textBrush, dim: !isKept);
                    ctx.DrawText(ft, new Point(x1 + 8, ribbonTop + 6));
                }
            }
        }

        // 5. Hover Timecode Guideline + Bubble
        if (_isPointerInside && _hoverX >= 0 && _hoverX <= w && _dragMode == DragMode.None)
        {
            ctx.DrawLine(_hoverCursorPen, new Point(_hoverX, rulerH), new Point(_hoverX, h));
            var hFrame = XToFrame(_hoverX, w, totalFrames, viewStartF, viewSpanF);
            var hSec = (double)hFrame / totalFrames * safeDur;
            var hStr = TimeSpan.FromSeconds(Math.Clamp(hSec, 0, safeDur)).ToString(@"hh\:mm\:ss\.f");
            var hFt = GetFormattedText(hStr, mono: true, bold: false, isLight, _labelBrush);
            var bx = Math.Clamp(_hoverX + 8, 4, Math.Max(4, w - 76));
            var bRect = new Rect(bx, 2, 70, 17);
            ctx.FillRectangle(_bubbleBgBrush, bRect, 4);
            ctx.DrawRectangle(null, _bubbleBorderPen, bRect, 4, 4);
            ctx.DrawText(hFt, new Point(bx + 5, 4));
        }

        // 6. Broadcast Playhead with soft glow halo
        if (CurrentFrame >= viewStartF - 2 && CurrentFrame <= viewEndF + 2)
        {
            var playX = Math.Clamp(FrameToX(CurrentFrame, w, viewStartF, viewSpanF), 0, w);
            ctx.DrawLine(_playheadGlowPen, new Point(playX, 0), new Point(playX, h));
            ctx.DrawLine(_playheadPen, new Point(playX, 0), new Point(playX, h));
            if (_cachedPlayheadGeometry is null || Math.Abs(_cachedPlayheadX - playX) > 0.25)
            {
                _cachedPlayheadX = playX;
                _cachedPlayheadGeometry = new PolylineGeometry(
                    [new Point(playX - 6, 0), new Point(playX + 6, 0), new Point(playX, 9.5)],
                    isFilled: true);
            }
            ctx.DrawGeometry(_playheadBrush, null, _cachedPlayheadGeometry);
        }

        // 7. Subtle Viewport Scroll Thumb when zoomed in
        if (ClampedZoom > 1.01)
        {
            var spanRatio = 1.0 / ClampedZoom;
            var thumbW = Math.Max(18.0, spanRatio * w);
            var thumbX = Math.Clamp(_viewStartRatio * w, 0.0, Math.Max(0.0, w - thumbW));
            ctx.FillRectangle(_scrollThumbBrush, new Rect(thumbX, h - 3.5, thumbW, 2.5), 1.2f);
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
        var props = e.GetCurrentPoint(this).Properties;
        if (!props.IsLeftButtonPressed)
        {
            // On right-click, select clicked segment for context menu without scrubbing playhead
            if (props.IsRightButtonPressed && Segments is { Count: > 0 })
            {
                var totalF = Math.Max(1, FrameCount);
                var (vsF, _, spF) = GetVisibleFrameWindow(totalF);
                var f = XToFrame(pt.X, Bounds.Width, totalF, vsF, spF);
                var hit = Segments.FirstOrDefault(s => f >= s.StartFrame && f < s.EndFrame);
                if (hit is not null)
                {
                    SelectedSegmentId = hit.Id;
                    SegmentClicked?.Invoke(hit.Id);
                }
            }
            return;
        }

        var totalFrames = Math.Max(1, FrameCount);
        var (viewStartF, _, viewSpanF) = GetVisibleFrameWindow(totalFrames);
        var edgeMode = HitTestSelectedEdge(pt, totalFrames, viewStartF, viewSpanF);

        _dragMode = edgeMode != DragMode.None ? edgeMode : DragMode.Scrub;
        _trimSegmentId = edgeMode != DragMode.None ? SelectedSegmentId : null;
        e.Pointer.Capture(this);

        if (_dragMode == DragMode.Scrub)
            HandlePointerPosition(pt, selectSegment: true);

        // Double-click on a segment ribbon plays that segment directly
        if (e.ClickCount >= 2 && _dragMode == DragMode.Scrub && Segments is { Count: > 0 })
        {
            var f = XToFrame(pt.X, Bounds.Width, totalFrames, viewStartF, viewSpanF);
            var hit = Segments.FirstOrDefault(s => f >= s.StartFrame && f < s.EndFrame);
            if (hit is not null)
                SegmentDoubleClicked?.Invoke(hit.Id);
        }
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        var pt = e.GetPosition(this);
        _isPointerInside = true;
        _hoverX = pt.X;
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
        _hoveredEdge = hoverEdge;
        _hoveredSegmentId = hoveredSeg;
        InvalidateVisual();
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        _isPointerInside = false;
        _hoverX = -1;
        _hoveredSegmentId = null;
        _hoveredEdge = DragMode.None;
        InvalidateVisual();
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
