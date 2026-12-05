using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using Avalonia.Threading;
using AutoCut.Media.Player;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// Inline double-buffered Avalonia video surface powered by libmpv's Render API.
/// Renders hardware-decoded frames directly into a two-buffer WriteableBitmap pool
/// with zero popup windows on macOS, zero Win32 HWND airspace glitches, and full
/// support for translucent Avalonia HUD overlays on top of live playback.
/// </summary>
public sealed class MpvVideoSurface : Control
{
    private readonly object _surfaceLock = new();
    private readonly AutoResetEvent _signal = new(false);
    private readonly Queue<WriteableBitmap> _pendingDispose = new();
    private LibMpvPlayer? _player;
    private WriteableBitmap? _front;
    private WriteableBitmap? _back;
    private int _targetWidth = 960;
    private int _targetHeight = 540;
    private int _pendingForceRedraw;
    private volatile bool _running;
    private volatile bool _suspended;
    private bool _hasFrame;
    private Thread? _renderThread;

    public static readonly StyledProperty<bool> IsRenderingSuspendedProperty =
        AvaloniaProperty.Register<MpvVideoSurface, bool>(nameof(IsRenderingSuspended));

    public bool IsRenderingSuspended
    {
        get => GetValue(IsRenderingSuspendedProperty);
        set => SetValue(IsRenderingSuspendedProperty, value);
    }

    static MpvVideoSurface()
    {
        IsRenderingSuspendedProperty.Changed.AddClassHandler<MpvVideoSurface>((ctl, args) =>
        {
            ctl._suspended = args.NewValue is true;
            if (!ctl._suspended)
            {
                Interlocked.Exchange(ref ctl._pendingForceRedraw, 1);
                ctl._signal.Set();
            }
        });
    }

    public event Action? SurfaceClicked;

    public MpvVideoSurface()
    {
        Cursor = new Cursor(StandardCursorType.Hand);
    }

    public bool HasFrame => _hasFrame;

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
        {
            SurfaceClicked?.Invoke();
            e.Handled = true;
        }
    }

    public void AttachPlayer(LibMpvPlayer? player)
    {
        if (ReferenceEquals(_player, player))
            return;

        if (_player is not null)
            _player.FrameReady -= OnPlayerFrameReady;

        _player = player;
        _hasFrame = false;

        if (_player is not null)
        {
            _player.FrameReady += OnPlayerFrameReady;
            StartRenderLoop();
            Interlocked.Exchange(ref _pendingForceRedraw, 1);
            _signal.Set();
        }
        else
        {
            StopRenderLoop();
        }
    }

    protected override void OnSizeChanged(SizeChangedEventArgs e)
    {
        base.OnSizeChanged(e);
        UpdateTargetSize(e.NewSize);
    }

    protected override void OnAttachedToVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnAttachedToVisualTree(e);
        UpdateTargetSize(Bounds.Size);
        if (_player is not null)
        {
            StartRenderLoop();
            Interlocked.Exchange(ref _pendingForceRedraw, 1);
            _signal.Set();
        }
    }

    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnDetachedFromVisualTree(e);
        StopRenderLoop();
    }

    private void UpdateTargetSize(Size logicalSize)
    {
        if (logicalSize.Width < 32 || logicalSize.Height < 32)
            return;

        var scale = TopLevel.GetTopLevel(this)?.RenderScaling ?? 1.0;
        var maxW = 1280.0;
        var maxH = 720.0;

        var w = Math.Min(maxW, logicalSize.Width * Math.Min(scale, 1.5));
        var h = Math.Min(maxH, logicalSize.Height * Math.Min(scale, 1.5));

        // Round width to a multiple of 16 pixels so stride (w * 4) is 64-byte SIMD-aligned for libmpv.
        var alignedW = Math.Max(64, ((int)Math.Round(w) + 15) & ~15);
        var alignedH = Math.Max(64, ((int)Math.Round(h) + 1) & ~1);

        if (alignedW == _targetWidth && alignedH == _targetHeight)
            return;

        _targetWidth = alignedW;
        _targetHeight = alignedH;
        Interlocked.Exchange(ref _pendingForceRedraw, 1);
        _signal.Set();
    }

    private void OnPlayerFrameReady()
    {
        if (_running)
            _signal.Set();
    }

    private void StartRenderLoop()
    {
        if (_running) return;
        _running = true;
        _renderThread = new Thread(RenderWorkerLoop)
        {
            Name = "AutoCut.MpvRenderLoop",
            IsBackground = true
        };
        _renderThread.Start();
    }

    private void StopRenderLoop()
    {
        _running = false;
        _signal.Set();
        try { _renderThread?.Join(250); } catch { }
        _renderThread = null;
    }

    private void RenderWorkerLoop()
    {
        while (_running)
        {
            var player = _player;
            var waitMs = _suspended ? 180 : ((player is not null && player.IsPlaying) ? 14 : 90);
            _signal.WaitOne(waitMs);
            if (!_running) break;
            if (_suspended) continue;

            player = _player;
            if (player is null || !player.IsLoaded || !player.IsHardwareActive)
                continue;

            var force = Interlocked.Exchange(ref _pendingForceRedraw, 0) != 0;
            var w = _targetWidth;
            var h = _targetHeight;

            WriteableBitmap? back;
            lock (_surfaceLock)
            {
                if (_back is null || _back.PixelSize.Width != w || _back.PixelSize.Height != h)
                {
                    if (_back is not null)
                        _pendingDispose.Enqueue(_back);
                    _back = new WriteableBitmap(
                        new PixelSize(w, h),
                        new Vector(96, 96),
                        PixelFormat.Bgra8888,
                        AlphaFormat.Opaque);
                }
                back = _back;
            }

            bool rendered;
            using (var fb = back.Lock())
            {
                rendered = player.RenderSoftwareFrame(fb.Address, fb.Size.Width, fb.Size.Height, fb.RowBytes, force);
            }

            if (!rendered)
                continue;

            lock (_surfaceLock)
            {
                (_front, _back) = (_back, _front);
                _hasFrame = true;
            }

            Dispatcher.UIThread.Post(() =>
            {
                InvalidateVisual();
                DrainPendingDispose();
            }, DispatcherPriority.Render);
        }
    }

    private void DrainPendingDispose()
    {
        List<WriteableBitmap>? retired = null;
        lock (_surfaceLock)
        {
            while (_pendingDispose.Count > 2)
            {
                retired ??= new List<WriteableBitmap>();
                retired.Add(_pendingDispose.Dequeue());
            }
        }
        if (retired is null) return;
        Dispatcher.UIThread.Post(() =>
        {
            foreach (var bmp in retired)
            {
                try { bmp.Dispose(); } catch { }
            }
        }, DispatcherPriority.Background);
    }

    public override void Render(DrawingContext context)
    {
        base.Render(context);
        var bounds = new Rect(Bounds.Size);
        if (bounds.Width <= 0 || bounds.Height <= 0)
            return;

        WriteableBitmap? frame;
        lock (_surfaceLock)
        {
            frame = _hasFrame ? _front : null;
        }

        if (frame is null)
            return;

        var src = new Rect(0, 0, frame.PixelSize.Width, frame.PixelSize.Height);
        // Aspect-fit letterbox cleanly inside bounds.
        var scale = Math.Min(bounds.Width / src.Width, bounds.Height / src.Height);
        var dw = src.Width * scale;
        var dh = src.Height * scale;
        var dst = new Rect((bounds.Width - dw) / 2.0, (bounds.Height - dh) / 2.0, dw, dh);

        context.DrawImage(frame, src, dst);
    }
}
