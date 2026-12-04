using Avalonia.Controls;
using Avalonia.Platform;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// Cross-platform native surface host for libmpv hardware-decoded video output
/// (VideoToolbox on macOS, D3D11VA on Windows, VA-API/X11 on Linux).
/// </summary>
public sealed class NativeVideoHost : NativeControlHost
{
    public event Action<nint>? NativeHandleReady;

    protected override IPlatformHandle CreateNativeControlCore(IPlatformHandle parent)
    {
        var handle = base.CreateNativeControlCore(parent);
        NativeHandleReady?.Invoke(handle.Handle);
        return handle;
    }
}
