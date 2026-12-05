namespace AutoCut.Media.Player;

public sealed record PlayerCapabilities(
    bool HardwareDecodeAvailable,
    string EngineName,
    string HardwareApi,
    string StatusMessage);

public interface IMediaPlayer : IDisposable
{
    PlayerCapabilities Capabilities { get; }
    bool IsLoaded { get; }
    bool IsPlaying { get; }
    double PositionSeconds { get; }
    double DurationSeconds { get; }
    bool Deinterlace { get; set; }

    event Action<double>? PositionChanged;
    event Action<bool>? PlaybackStateChanged;
    event Action<PlayerCapabilities>? CapabilitiesChanged;

    void AttachWindowHandle(nint nativeHandle);
    void LoadFile(string path, double startSeconds = 0);
    void Play();
    void Pause();
    void TogglePlayPause();
    void SeekSeconds(double seconds);
    void SeekKeyframe(int direction, IReadOnlyList<double>? keyframeSeconds = null);
    void StepFrames(int delta);
    void SetAudioTrack(int mpvTrackId);
    void SetLoopRange(double? startSeconds, double? endSeconds);
}
