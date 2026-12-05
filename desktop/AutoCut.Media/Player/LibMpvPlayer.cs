using System.Globalization;
using System.Runtime.InteropServices;

namespace AutoCut.Media.Player;

/// <summary>
/// Cross-platform hardware-decoded video player backed by libmpv Render API
/// (VideoToolbox on macOS, D3D11VA on Windows, VA-API on Linux via hwdec=auto-copy + vo=libmpv).
/// Renders directly into Avalonia's inline WriteableBitmap surface with zero popup windows
/// and zero Win32 HWND airspace conflicts.
/// </summary>
public sealed class LibMpvPlayer : IMediaPlayer
{
    private readonly object _mpvGate = new();
    private readonly object _renderGate = new();
    private nint _ctx;
    private nint _renderCtx;
    private LibMpvNative.MpvRenderUpdateCallbackDelegate? _updateCallbackDelegate;
    private Timer? _pollTimer;
    private bool _deinterlace;
    private bool _isPlaying;
    private bool _isMuted;
    private double _volume = 100.0;
    private double _positionSeconds;
    private double _durationSeconds;
    private double _playbackSpeed = 1.0;
    private double? _loopStart;
    private double? _loopEnd;
    private long _seekGuardUntilTicks;
    private long _playStateGuardUntilTicks;
    private volatile bool _desiredPlaying;
    private bool _initializedOk;
    private bool _disposed;

    public PlayerCapabilities Capabilities { get; private set; }
    public bool IsLoaded { get; private set; }
    public bool IsHardwareActive => _initializedOk && _ctx != 0 && _renderCtx != 0;
    public bool IsPlaying => _isPlaying;
    public double PositionSeconds => _positionSeconds;
    public double DurationSeconds => _durationSeconds;
    public double PlaybackSpeed => _playbackSpeed;
    public double Volume => _volume;
    public bool IsMuted => _isMuted;

    public bool Deinterlace
    {
        get => _deinterlace;
        set
        {
            _deinterlace = value;
            RunMpvAsync(() =>
            {
                if (_ctx != 0)
                    LibMpvNative.SetPropertyString?.Invoke(_ctx, "deinterlace", value ? "yes" : "no");
            });
        }
    }

    public event Action<double>? PositionChanged;
    public event Action<bool>? PlaybackStateChanged;
    public event Action? FrameReady;

    public LibMpvPlayer()
    {
        if (LibMpvNative.HasRenderApi)
        {
            Capabilities = new PlayerCapabilities(
                HardwareDecodeAvailable: true,
                EngineName: "libmpv",
                HardwareApi: LibMpvNative.ExpectedHardwareApi,
                StatusMessage: $"libmpv · {LibMpvNative.ExpectedHardwareApi}");
        }
        else
        {
            Capabilities = new PlayerCapabilities(
                HardwareDecodeAvailable: false,
                EngineName: "FFmpeg",
                HardwareApi: "FFmpeg Frame",
                StatusMessage: "FFmpeg frame preview");
        }
    }

    /// <summary>
    /// Retained for interface compatibility; embedded Render API requires no OS native window handle.
    /// </summary>
    public void AttachWindowHandle(nint nativeHandle)
    {
        // Intentionally unused — vo=libmpv renders directly into MpvVideoSurface's Avalonia WriteableBitmap.
    }

    private void EnsureInitializedCore()
    {
        if (_disposed || _ctx != 0 || !LibMpvNative.HasRenderApi || LibMpvNative.Create is null)
            return;

        _ctx = LibMpvNative.Create();
        if (_ctx == 0)
            return;

        // vo=libmpv NEVER opens an external OS window (fixes macOS popup window completely).
        // hwdec=auto-copy decodes on GPU (VideoToolbox / D3D11VA / VA-API) and transfers cleanly for inline presentation.
        LibMpvNative.SetOptionString?.Invoke(_ctx, "vo", "libmpv");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hwdec", "auto-copy");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "sws-scaler", "fast-bilinear");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "sws-fast", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "keep-open", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "idle", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "pause", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hr-seek", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hr-seek-framedrop", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "deinterlace", _deinterlace ? "yes" : "auto");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "osc", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "osd-level", "0");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "input-default-bindings", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "input-vo-keyboard", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "audio-fallback-to-null", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "volume", ((int)Math.Clamp(_volume, 0, 100)).ToString(CultureInfo.InvariantCulture));
        LibMpvNative.SetOptionString?.Invoke(_ctx, "mute", _isMuted ? "yes" : "no");

        var rc = LibMpvNative.Initialize?.Invoke(_ctx) ?? -1;
        if (rc < 0)
        {
            LibMpvNative.TerminateDestroy?.Invoke(_ctx);
            _ctx = 0;
            _initializedOk = false;
            return;
        }

        var createParams = new[]
        {
            new LibMpvNative.MpvRenderParam
            {
                Type = LibMpvNative.RenderParamApiType,
                Data = LibMpvNative.ApiTypeSwPtr
            },
            new LibMpvNative.MpvRenderParam { Type = LibMpvNative.RenderParamInvalid, Data = 0 }
        };

        var rrc = LibMpvNative.RenderContextCreate?.Invoke(out _renderCtx, _ctx, createParams) ?? -1;
        if (rrc < 0 || _renderCtx == 0)
        {
            LibMpvNative.TerminateDestroy?.Invoke(_ctx);
            _ctx = 0;
            _renderCtx = 0;
            _initializedOk = false;
            return;
        }

        _updateCallbackDelegate = OnMpvRenderUpdate;
        var cbPtr = Marshal.GetFunctionPointerForDelegate(_updateCallbackDelegate);
        LibMpvNative.RenderContextSetUpdateCallback?.Invoke(_renderCtx, cbPtr, 0);

        _initializedOk = true;
        _pollTimer = new Timer(PollPlaybackState, null, 33, 33);
    }

    private void OnMpvRenderUpdate(nint _)
    {
        // Per mpv/render.h: NEVER call mpv_* inside this callback — only signal the render thread.
        if (!_disposed)
            FrameReady?.Invoke();
    }

    /// <summary>
    /// Renders the latest decoded video frame directly into the caller's locked BGRA framebuffer.
    /// Safe to call from a dedicated background render thread without locking _mpvGate.
    /// </summary>
    public bool RenderSoftwareFrame(nint destinationPtr, int width, int height, int strideBytes, bool forceRedraw = false)
    {
        if (_disposed || destinationPtr == 0 || width <= 0 || height <= 0 || strideBytes < width * 4)
            return false;

        lock (_renderGate)
        {
            var rctx = _renderCtx;
            if (_disposed || rctx == 0 || LibMpvNative.RenderContextRender is null)
                return false;

            var flags = LibMpvNative.RenderContextUpdate?.Invoke(rctx) ?? 0UL;
            if (!forceRedraw && (flags & LibMpvNative.RenderUpdateFrame) == 0)
                return false;

            var size = new[] { width, height };
            var stride = (nint)strideBytes;
            var block = 0;

            var hSize = GCHandle.Alloc(size, GCHandleType.Pinned);
            var hStride = GCHandle.Alloc(stride, GCHandleType.Pinned);
            var hBlock = GCHandle.Alloc(block, GCHandleType.Pinned);
            try
            {
                var renderParams = new[]
                {
                    new LibMpvNative.MpvRenderParam
                    {
                        Type = LibMpvNative.RenderParamSwSize,
                        Data = hSize.AddrOfPinnedObject()
                    },
                    new LibMpvNative.MpvRenderParam
                    {
                        Type = LibMpvNative.RenderParamSwFormat,
                        Data = LibMpvNative.SwFormatBgr0Ptr
                    },
                    new LibMpvNative.MpvRenderParam
                    {
                        Type = LibMpvNative.RenderParamSwStride,
                        Data = hStride.AddrOfPinnedObject()
                    },
                    new LibMpvNative.MpvRenderParam
                    {
                        Type = LibMpvNative.RenderParamSwPointer,
                        Data = destinationPtr
                    },
                    new LibMpvNative.MpvRenderParam
                    {
                        Type = LibMpvNative.RenderParamBlockForTargetTime,
                        Data = hBlock.AddrOfPinnedObject()
                    },
                    new LibMpvNative.MpvRenderParam { Type = LibMpvNative.RenderParamInvalid, Data = 0 }
                };

                var rc = LibMpvNative.RenderContextRender(rctx, renderParams);
                if (rc >= 0)
                    LibMpvNative.RenderContextReportSwap?.Invoke(rctx);
                return rc >= 0;
            }
            finally
            {
                hBlock.Free();
                hStride.Free();
                hSize.Free();
            }
        }
    }

    public void LoadFile(string path)
    {
        IsLoaded = true;
        _positionSeconds = 0;
        _desiredPlaying = false;
        _isPlaying = false;
        PlaybackStateChanged?.Invoke(false);
        PositionChanged?.Invoke(0);

        RunMpvAsync(() =>
        {
            EnsureInitializedCore();
            LoadFileCore(path);
        });
    }

    private void LoadFileCore(string path)
    {
        if (_ctx == 0) return;
        var escaped = path.Replace("\\", "\\\\").Replace("\"", "\\\"");
        LibMpvNative.CommandString?.Invoke(_ctx, $"loadfile \"{escaped}\" replace");
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", _desiredPlaying ? "no" : "yes");
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "deinterlace", _deinterlace ? "yes" : "no");
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "speed", _playbackSpeed.ToString("F2", CultureInfo.InvariantCulture));
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "volume", ((int)Math.Clamp(_volume, 0, 100)).ToString(CultureInfo.InvariantCulture));
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "mute", _isMuted ? "yes" : "no");
    }

    public void Play()
    {
        _desiredPlaying = true;
        Volatile.Write(ref _playStateGuardUntilTicks, Environment.TickCount64 + 500);
        SetPlaying(true);
        RunMpvAsync(() =>
        {
            EnsureInitializedCore();
            if (_ctx != 0)
            {
                if (LibMpvNative.GetPropertyFlag is not null &&
                    LibMpvNative.GetPropertyFlag(_ctx, "eof-reached", LibMpvNative.MpvFormatFlag, out var eof) == 0 &&
                    eof != 0)
                {
                    LibMpvNative.CommandString?.Invoke(_ctx, "seek 0 absolute exact");
                }
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", _desiredPlaying ? "no" : "yes");
                FrameReady?.Invoke();
            }
        });
    }

    public void Pause()
    {
        _desiredPlaying = false;
        Volatile.Write(ref _playStateGuardUntilTicks, Environment.TickCount64 + 400);
        SetPlaying(false);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", _desiredPlaying ? "no" : "yes");
        });
    }

    public void TogglePlayPause()
    {
        if (_isPlaying) Pause();
        else Play();
    }

    public void SetPlaybackSpeed(double speed)
    {
        _playbackSpeed = Math.Clamp(speed, 0.25, 4.0);
        var speedStr = _playbackSpeed.ToString("F2", CultureInfo.InvariantCulture);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "speed", speedStr);
        });
    }

    public void SetVolume(double volumePercent)
    {
        _volume = Math.Clamp(volumePercent, 0, 100);
        var volStr = ((int)Math.Round(_volume)).ToString(CultureInfo.InvariantCulture);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "volume", volStr);
        });
    }

    public void SetMute(bool muted)
    {
        _isMuted = muted;
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "mute", muted ? "yes" : "no");
        });
    }

    public void SeekSeconds(double seconds)
    {
        var clamped = Math.Max(0, seconds);
        _positionSeconds = clamped;
        Volatile.Write(ref _seekGuardUntilTicks, Environment.TickCount64 + 420);
        PositionChanged?.Invoke(clamped);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                var s = clamped.ToString("F6", CultureInfo.InvariantCulture);
                LibMpvNative.CommandString?.Invoke(_ctx, $"seek {s} absolute exact");
                FrameReady?.Invoke();
            }
        });
    }

    public void SeekKeyframe(int direction)
    {
        SetPlaying(false);
        Volatile.Write(ref _seekGuardUntilTicks, Environment.TickCount64 + 300);
        var delta = direction >= 0 ? "1" : "-1";
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "yes");
                LibMpvNative.CommandString?.Invoke(_ctx, $"seek {delta} relative+keyframes");
                FrameReady?.Invoke();
            }
        });
    }

    public void StepFrames(int delta)
    {
        SetPlaying(false);
        Volatile.Write(ref _seekGuardUntilTicks, Environment.TickCount64 + 300);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                var cmd = delta >= 0 ? "frame-step" : "frame-back-step";
                for (var i = 0; i < Math.Abs(delta); i++)
                    LibMpvNative.CommandString?.Invoke(_ctx, cmd);
                FrameReady?.Invoke();
            }
        });
    }

    public void CaptureSnapshot(string destPath)
    {
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                var escaped = destPath.Replace("\\", "\\\\").Replace("\"", "\\\"");
                LibMpvNative.CommandString?.Invoke(_ctx, $"screenshot-to-file \"{escaped}\" video");
            }
        });
    }

    public void SetAudioTrack(int mpvTrackId)
    {
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "aid", mpvTrackId <= 0 ? "no" : mpvTrackId.ToString(CultureInfo.InvariantCulture));
        });
    }

    public void SetLoopRange(double? startSeconds, double? endSeconds)
    {
        _loopStart = startSeconds;
        _loopEnd = endSeconds;
    }

    private void RunMpvAsync(Action action)
    {
        if (_disposed) return;
        _ = Task.Run(() =>
        {
            lock (_mpvGate)
            {
                if (_disposed) return;
                try { action(); } catch { }
            }
        });
    }

    private void PollPlaybackState(object? state)
    {
        if (_disposed || !IsLoaded) return;
        if (!Monitor.TryEnter(_mpvGate)) return;
        try
        {
            if (_disposed || _ctx == 0) return;

            // Drain pending mpv core events non-blockingly so the internal event queue stays clear.
            if (LibMpvNative.WaitEvent is not null)
            {
                for (var i = 0; i < 8; i++)
                {
                    var evPtr = LibMpvNative.WaitEvent(_ctx, 0.0);
                    if (evPtr == 0 || Marshal.ReadInt32(evPtr) == 0)
                        break;
                }
            }

            var inSeekGuard = Environment.TickCount64 < Volatile.Read(ref _seekGuardUntilTicks);
            if (!inSeekGuard &&
                LibMpvNative.GetPropertyDouble is not null &&
                LibMpvNative.GetPropertyDouble(_ctx, "time-pos", LibMpvNative.MpvFormatDouble, out var pos) == 0)
            {
                if (Math.Abs(pos - _positionSeconds) > 0.015)
                {
                    _positionSeconds = pos;
                    PositionChanged?.Invoke(pos);
                }
                if (_loopStart.HasValue && _loopEnd.HasValue && _isPlaying && pos >= _loopEnd.Value)
                {
                    var s = _loopStart.Value.ToString("F6", CultureInfo.InvariantCulture);
                    LibMpvNative.CommandString?.Invoke(_ctx, $"seek {s} absolute exact");
                }
            }

            if (LibMpvNative.GetPropertyDouble is not null &&
                LibMpvNative.GetPropertyDouble(_ctx, "duration", LibMpvNative.MpvFormatDouble, out var dur) == 0)
            {
                _durationSeconds = dur;
            }

            if (Environment.TickCount64 >= Volatile.Read(ref _playStateGuardUntilTicks) &&
                LibMpvNative.GetPropertyFlag is not null &&
                LibMpvNative.GetPropertyFlag(_ctx, "pause", LibMpvNative.MpvFormatFlag, out var paused) == 0)
            {
                var actualPlaying = paused == 0;
                _desiredPlaying = actualPlaying;
                SetPlaying(actualPlaying);
            }
        }
        finally
        {
            Monitor.Exit(_mpvGate);
        }
    }

    private void SetPlaying(bool playing)
    {
        if (_isPlaying == playing) return;
        _isPlaying = playing;
        PlaybackStateChanged?.Invoke(playing);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pollTimer?.Dispose();
        _pollTimer = null;

        // Per mpv/render.h: ALWAYS free render context before destroying mpv core.
        nint rctx;
        lock (_renderGate)
        {
            rctx = _renderCtx;
            _renderCtx = 0;
            if (rctx != 0)
            {
                try
                {
                    LibMpvNative.RenderContextSetUpdateCallback?.Invoke(rctx, 0, 0);
                    LibMpvNative.RenderContextFree?.Invoke(rctx);
                }
                catch { }
            }
        }

        lock (_mpvGate)
        {
            if (_ctx != 0)
            {
                try { LibMpvNative.TerminateDestroy?.Invoke(_ctx); } catch { }
                _ctx = 0;
            }
        }
    }
}
