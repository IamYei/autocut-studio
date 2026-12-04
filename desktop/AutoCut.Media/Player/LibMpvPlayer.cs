using System.Globalization;

namespace AutoCut.Media.Player;

/// <summary>
/// Cross-platform hardware-accelerated video player backed by libmpv
/// (VideoToolbox / D3D11VA / VA-API / NVDEC) with automatic fallback to
/// exact source-frame stepping when libmpv is unavailable.
/// </summary>
public sealed class LibMpvPlayer : IMediaPlayer
{
    private nint _ctx;
    private nint _wid;
    private Timer? _pollTimer;
    private bool _deinterlace = true;
    private bool _isPlaying;
    private double _positionSeconds;
    private double _durationSeconds;
    private double? _loopStart;
    private double? _loopEnd;
    private bool _disposed;

    public PlayerCapabilities Capabilities { get; }
    public bool IsLoaded { get; private set; }
    public bool IsPlaying => _isPlaying;
    public double PositionSeconds => _positionSeconds;
    public double DurationSeconds => _durationSeconds;

    public bool Deinterlace
    {
        get => _deinterlace;
        set
        {
            _deinterlace = value;
            if (_ctx != 0)
                LibMpvNative.SetPropertyString?.Invoke(_ctx, "deinterlace", value ? "yes" : "no");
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
                StatusMessage: $"Hardware decoding active via {LibMpvNative.ExpectedHardwareApi}");
        }
        else
        {
            Capabilities = new PlayerCapabilities(
                HardwareDecodeAvailable: false,
                EngineName: "Exact-Frame Fallback",
                HardwareApi: "FFmpeg Source-Frame Preview",
                StatusMessage: "libmpv not detected; using exact source-frame preview mode.");
        }
    }

    public void AttachWindowHandle(nint nativeHandle)
    {
        _wid = nativeHandle;
        EnsureInitialized();
    }

    private void EnsureInitialized()
    {
        if (_ctx != 0 || !LibMpvNative.IsAvailable || LibMpvNative.Create is null)
            return;

        _ctx = LibMpvNative.Create();
        if (_ctx == 0)
            return;

        LibMpvNative.SetOptionString?.Invoke(_ctx, "hwdec", "auto-safe");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "keep-open", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "pause", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "hr-seek", "yes");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "deinterlace", _deinterlace ? "yes" : "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "tone-mapping", "auto");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "osc", "no");
        LibMpvNative.SetOptionString?.Invoke(_ctx, "input-default-bindings", "no");
        if (_wid != 0)
        {
            var widVal = (long)_wid;
            LibMpvNative.SetPropertyInt64?.Invoke(_ctx, "wid", LibMpvNative.MpvFormatInt64, ref widVal);
        }
        else
        {
            LibMpvNative.SetOptionString?.Invoke(_ctx, "vo", "null");
        }

        LibMpvNative.Initialize?.Invoke(_ctx);
        _pollTimer = new Timer(PollPlaybackState, null, 40, 40);
    }

    public void LoadFile(string path)
    {
        EnsureInitialized();
        IsLoaded = true;
        _positionSeconds = 0;
        if (_ctx != 0)
        {
            var escaped = path.Replace("\\", "\\\\").Replace("\"", "\\\"");
            LibMpvNative.CommandString?.Invoke(_ctx, $"loadfile \"{escaped}\" replace");
            LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "yes");
        }
        _isPlaying = false;
        PlaybackStateChanged?.Invoke(false);
        PositionChanged?.Invoke(0);
    }

    public void Play()
    {
        if (_ctx != 0)
            LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "no");
        SetPlaying(true);
    }

    public void Pause()
    {
        if (_ctx != 0)
            LibMpvNative.SetPropertyString?.Invoke(_ctx, "pause", "yes");
        SetPlaying(false);
    }

    public void TogglePlayPause()
    {
        if (_isPlaying) Pause();
        else Play();
    }

    public void SeekSeconds(double seconds)
    {
        var clamped = Math.Max(0, seconds);
        _positionSeconds = clamped;
        if (_ctx != 0)
        {
            var s = clamped.ToString("F6", CultureInfo.InvariantCulture);
            LibMpvNative.CommandString?.Invoke(_ctx, $"seek {s} absolute exact");
        }
        PositionChanged?.Invoke(clamped);
    }

    public void StepFrames(int delta)
    {
        if (_ctx != 0)
        {
            var cmd = delta >= 0 ? "frame-step" : "frame-back-step";
            for (var i = 0; i < Math.Abs(delta); i++)
                LibMpvNative.CommandString?.Invoke(_ctx, cmd);
        }
        SetPlaying(false);
    }

    public void SetAudioTrack(int mpvTrackId)
    {
        if (_ctx != 0)
            LibMpvNative.SetPropertyString?.Invoke(_ctx, "aid", mpvTrackId <= 0 ? "no" : mpvTrackId.ToString(CultureInfo.InvariantCulture));
    }

    public void SetLoopRange(double? startSeconds, double? endSeconds)
    {
        _loopStart = startSeconds;
        _loopEnd = endSeconds;
    }

    private void PollPlaybackState(object? state)
    {
        if (_disposed || _ctx == 0 || !IsLoaded)
            return;

        if (LibMpvNative.GetPropertyDouble is not null &&
            LibMpvNative.GetPropertyDouble(_ctx, "time-pos", LibMpvNative.MpvFormatDouble, out var pos) == 0)
        {
            if (Math.Abs(pos - _positionSeconds) > 0.005)
            {
                _positionSeconds = pos;
                PositionChanged?.Invoke(pos);
            }
            if (_loopStart.HasValue && _loopEnd.HasValue && _isPlaying && pos >= _loopEnd.Value)
            {
                SeekSeconds(_loopStart.Value);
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

    private void SetPlaying(bool value)
    {
        if (_isPlaying == value)
            return;
        _isPlaying = value;
        PlaybackStateChanged?.Invoke(value);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _pollTimer?.Dispose();
        if (_ctx != 0)
        {
            LibMpvNative.TerminateDestroy?.Invoke(_ctx);
            _ctx = 0;
        }
    }
}
