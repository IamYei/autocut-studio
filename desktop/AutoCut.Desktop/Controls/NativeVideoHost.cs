using Avalonia.Controls;
using Avalonia.Platform;

namespace AutoCut.Desktop.Controls;

/// <summary>
/// Cross-platform native surface host for libmpv hardware-decoded video output
/// (VideoToolbox on macOS, D3D11VA on Windows, VA-API/X11 on Linux).
/// Guarded so missing native handles or platform quirks never crash the Cut stage.
/// </summary>
public sealed class NativeVideoHost : NativeControlHost
{
    public event Action<nint>? NativeHandleReady;

    protected override IPlatformHandle CreateNativeControlCore(IPlatformHandle parent)
    {
        var handle = base.CreateNativeControlCore(parent);
        try
        {
            if (handle.Handle != 0)
                NativeHandleReady?.Invoke(handle.Handle);
        }
        catch
        {
            // Never allow native libmpv attachment errors to crash UI rendering.
        }
        return handle;
    }
}
