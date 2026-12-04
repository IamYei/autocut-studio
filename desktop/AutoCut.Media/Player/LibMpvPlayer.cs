using System.Globalization;

namespace AutoCut.Media.Player;

/// <summary>
/// Cross-platform hardware-accelerated video player backed by libmpv
/// (D3D11VA on Windows, VideoToolbox on macOS, VA-API on Linux).
/// Supports smooth 60fps playback, frame-step, keyframe-step, speed, volume/mute,
/// audio track switching, loop range, and PNG frame capture.
/// </summary>
public sealed class LibMpvPlayer : IMediaPlayer
{
    private readonly object _mpvGate = new();
    private nint _ctx;
    private nint _wid;
    private Timer? _pollTimer;
    private bool _deinterlace = true;
    private bool _isPlaying;
    private bool _isMuted;
    private double _volume = 100.0;
    private double _positionSeconds;
    private double _durationSeconds;
    private double _playbackSpeed = 1.0;
    private double? _loopStart;
    private double? _loopEnd;
    private string? _pendingFilePath;
    private bool _initializedOk;
    private bool _disposed;

    public PlayerCapabilities Capabilities { get; private set; }
    public bool IsLoaded { get; private set; }
    public bool IsHardwareActive => _initializedOk && _ctx != 0;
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

    public LibMpvPlayer()
    {
        if (LibMpvNative.IsAvailable)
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

    public void AttachWindowHandle(nint nativeHandle)
    {
        if (nativeHandle == 0) return;
        _wid = nativeHandle;
        RunMpvAsync(() =>
        {
            EnsureInitializedCore();
            if (!string.IsNullOrWhiteSpace(_pendingFilePath) && _ctx != 0)
            {
                var p = _pendingFilePath;
                _pendingFilePath = null;
                LoadFileCore(p);
            }
        });
    }

    private void EnsureInitializedCore()
    {
        if (_disposed || _ctx != 0 || !LibMpvNative.IsAvailable || LibMpvNative.Create is null)
            return;

        _ctx = LibMpvNative.Create();
        if (_ctx == 0)
            return;

        LibMpvNative.SetOptionString?.Invoke(_ctx, "vo", "gpu");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hwdec", "auto-safe");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "keep-open", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "idle", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "pause", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hr-seek", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hr-seek-framedrop", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "deinterlace", _deinterlace ? "yes" : "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "tone-mapping", "auto");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "osc", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "osd-level", "0");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "input-default-bindings", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "input-vo-keyboard", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "volume", ((int)Math.Clamp(_volume, 0, 100)).ToString(CultureInfo.InvariantCulture));
        LibMpvNative.SetOptionString?.Invoke(_ctx, "mute", _isMuted ? "yes" : "no");

        if (_wid != 0)
        {
            var widVal = (long)_wid;
            LibMpvNative.SetOptionInt64?.Invoke(_ctx, "wid", LibMpvNative.MpvFormatInt64, ref widVal);
        }
        else
        {
            LibMpvNative.SetOptionString?.Invoke(_ctx, "vo", "null");
        }

        var rc = LibMpvNative.Initialize?.Invoke(_ctx) ?? -1;
        if (rc < 0)
        {
            LibMpvNative.TerminateDestroy?.Invoke(_ctx);
            _ctx = 0;
            _initializedOk = false;
            return;
        }

        _initializedOk = true;
        _pollTimer = new Timer(PollPlaybackState, null, 33, 33);
    }

    public void LoadFile(string path)
    {
        IsLoaded = true;
        _positionSeconds = 0;
        _isPlaying = false;
        PlaybackStateChanged?.Invoke(false);
        PositionChanged?.Invoke(0);

        RunMpvAsync(() =>
        {
            if (_ctx == 0 && _wid == 0 && LibMpvNative.IsAvailable)
            {
                _pendingFilePath = path;
                return;
            }
            EnsureInitializedCore();
            LoadFileCore(path);
        });
    }

    private void LoadFileCore(string path)
    {
        if (_ctx == 0) return;
        var escaped = path.Replace("\\", "\\\\").Replace("\"", "\\\"");
        LibMpvNative.CommandString?.Invoke(_ctx, $"loadfile \"{escaped}\" replace");
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "yes");
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "speed", _playbackSpeed.ToString("F2", CultureInfo.InvariantCulture));
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "volume", ((int)Math.Clamp(_volume, 0, 100)).ToString(CultureInfo.InvariantCulture));
        LibMpvNative.SetPropertyString?.Invoke(_ctx, "mute", _isMuted ? "yes" : "no");
    }

    public void Play()
    {
        SetPlaying(true);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "no");
        });
    }

    public void Pause()
    {
        SetPlaying(false);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "yes");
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
        PositionChanged?.Invoke(clamped);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                var s = clamped.ToString("F6", CultureInfo.InvariantCulture);
                LibMpvNative.CommandString?.Invoke(_ctx, $"seek {s} absolute exact");
            }
        });
    }

    public void SeekKeyframe(int direction)
    {
        SetPlaying(false);
        var delta = direction >= 0 ? "1" : "-1";
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "yes");
                LibMpvNative.CommandString?.Invoke(_ctx, $"seek {delta} relative+keyframes");
            }
        });
    }

    public void StepFrames(int delta)
    {
        SetPlaying(false);
        RunMpvAsync(() =>
        {
            if (_ctx != 0)
            {
                var cmd = delta >= 0 ? "frame-step" : "frame-back-step";
                for (var i = 0; i < Math.Abs(delta); i++)
                    LibMpvNative.CommandString?.Invoke(_ctx, cmd);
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

            if (LibMpvNative.GetPropertyDouble is not null &&
                LibMpvNative.GetPropertyDouble(_ctx, "time-pos", LibMpvNative.MpvFormatDouble, out var pos) == 0)
            {
                if (Math.Abs(pos - _positionSeconds) > 0.008)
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

            if (LibMpvNative.GetPropertyFlag is not null &&
                LibMpvNative.GetPropertyFlag(_ctx, "pause", LibMpvNative.MpvFormatFlag, out var paused) == 0)
            {
                SetPlaying(paused == 0);
            }
        }
        finally
        {
            Monitor.Exit(_mpvGate);
        }
    }

    private void SetPlaying(bool value)
    {
        if (_isPlaying == value) return;
        _isPlaying = value;
        PlaybackStateChanged?.Invoke(value);
    }

    public void Dispose()
    {
        lock (_mpvGate)
        {
            if (_disposed) return;
            _disposed = true;
            _pollTimer?.Dispose();
            if (_ctx != 0)
            {
                LibMpvNative.TerminateDestroy?.Invoke(_ctx);
                _ctx = 0;
            }
        }
    }
}
