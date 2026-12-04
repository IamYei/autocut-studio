using System.Runtime.InteropServices;

namespace AutoCut.Media.Player;

/// <summary>
/// Dynamic runtime P/Invoke binding for libmpv across Windows, macOS, and Linux.
/// Loads libmpv via NativeLibrary.TryLoad so AutoCut remains LGPL-compliant and
/// gracefully degrades to exact source-frame preview when libmpv is absent.
/// </summary>
internal static class LibMpvNative
{
    public const int MpvFormatDouble = 5;
    public const int MpvFormatFlag = 3;
    public const int MpvFormatInt64 = 4;

    private static nint _libHandle;
    private static bool _probed;

    private static nint GetOrLoadLibrary()
    {
        if (_probed)
            return _libHandle;
        _probed = true;

        foreach (var candidate in CandidateLibraryPaths())
        {
            if (NativeLibrary.TryLoad(candidate, out var handle))
            {
                _libHandle = handle;
                BindExports(handle);
                break;
            }
        }
        return _libHandle;
    }

    public static bool IsAvailable => GetOrLoadLibrary() != 0;

    public static string ExpectedHardwareApi =>
        OperatingSystem.IsMacOS() ? "VideoToolbox (macOS)" :
        OperatingSystem.IsWindows() ? "D3D11VA / NVDEC (Windows)" :
        "VA-API / NVDEC (Linux)";

    private static IEnumerable<string> CandidateLibraryPaths()
    {
        var baseDir = AppContext.BaseDirectory;
        if (OperatingSystem.IsMacOS())
        {
            return
            [
                Path.Combine(baseDir, "libmpv.2.dylib"),
                Path.Combine(baseDir, "libmpv.dylib"),
                "/opt/homebrew/lib/libmpv.2.dylib",
                "/usr/local/lib/libmpv.2.dylib",
                "libmpv.2.dylib",
                "libmpv.dylib"
            ];
        }
        if (OperatingSystem.IsWindows())
        {
            return
            [
                Path.Combine(baseDir, "libmpv-2.dll"),
                Path.Combine(baseDir, "mpv-2.dll"),
                "libmpv-2.dll",
                "mpv-2.dll"
            ];
        }
        return
        [
            Path.Combine(baseDir, "libmpv.so.2"),
            "/usr/lib/x86_64-linux-gnu/libmpv.so.2",
            "/usr/lib/aarch64-linux-gnu/libmpv.so.2",
            "/usr/lib/libmpv.so.2",
            "libmpv.so.2",
            "libmpv.so"
        ];
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint MpvCreateDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvInitializeDelegate(nint ctx);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void MpvTerminateDestroyDelegate(nint ctx);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvSetOptionStringDelegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string data);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvSetPropertyStringDelegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string data);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvCommandStringDelegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string args);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvGetPropertyDoubleDelegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        int format,
        out double data);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvGetPropertyFlagDelegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        int format,
        out int data);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvSetPropertyInt64Delegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        int format,
        ref long data);

    internal static MpvCreateDelegate? Create;
    internal static MpvInitializeDelegate? Initialize;
    internal static MpvTerminateDestroyDelegate? TerminateDestroy;
    internal static MpvSetOptionStringDelegate? SetOptionString;
    internal static MpvSetPropertyStringDelegate? SetPropertyString;
    internal static MpvCommandStringDelegate? CommandString;
    internal static MpvGetPropertyDoubleDelegate? GetPropertyDouble;
    internal static MpvGetPropertyFlagDelegate? GetPropertyFlag;
    internal static MpvSetPropertyInt64Delegate? SetPropertyInt64;

    private static void BindExports(nint handle)
    {
        Create = GetExport<MpvCreateDelegate>(handle, "mpv_create");
        Initialize = GetExport<MpvInitializeDelegate>(handle, "mpv_initialize");
        TerminateDestroy = GetExport<MpvTerminateDestroyDelegate>(handle, "mpv_terminate_destroy");
        SetOptionString = GetExport<MpvSetOptionStringDelegate>(handle, "mpv_set_option_string");
        SetPropertyString = GetExport<MpvSetPropertyStringDelegate>(handle, "mpv_set_property_string");
        CommandString = GetExport<MpvCommandStringDelegate>(handle, "mpv_command_string");
        GetPropertyDouble = GetExport<MpvGetPropertyDoubleDelegate>(handle, "mpv_get_property");
        GetPropertyFlag = GetExport<MpvGetPropertyFlagDelegate>(handle, "mpv_get_property");
        SetPropertyInt64 = GetExport<MpvSetPropertyInt64Delegate>(handle, "mpv_set_property");
    }

    private static T? GetExport<T>(nint handle, string symbol) where T : Delegate =>
        NativeLibrary.TryGetExport(handle, symbol, out var ptr)
            ? Marshal.GetDelegateForFunctionPointer<T>(ptr)
            : null;
}
