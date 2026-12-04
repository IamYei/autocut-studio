using System.Runtime.InteropServices;

namespace AutoCut.Media.Player;

/// <summary>
/// Dynamic runtime P/Invoke binding for libmpv (client + software Render API) across Windows, macOS, and Linux.
/// Loads libmpv via NativeLibrary.TryLoad so AutoCut remains MIT/LGPL-clean, renders 100% inline inside Avalonia
/// (zero floating Cocoa windows on macOS, zero Win32 HWND airspace bugs), and degrades cleanly to exact-frame preview
/// if libmpv is absent.
/// </summary>
internal static class LibMpvNative
{
    public const int MpvFormatFlag = 3;
    public const int MpvFormatInt64 = 4;
    public const int MpvFormatDouble = 5;

    // mpv_render_param_type (from mpv/render.h)
    public const int RenderParamInvalid = 0;
    public const int RenderParamApiType = 1;
    public const int RenderParamBlockForTargetTime = 12;
    public const int RenderParamSwSize = 17;
    public const int RenderParamSwFormat = 18;
    public const int RenderParamSwStride = 19;
    public const int RenderParamSwPointer = 20;

    public const ulong RenderUpdateFrame = 1UL << 0;

    [StructLayout(LayoutKind.Sequential)]
    internal struct MpvRenderParam
    {
        public int Type;
        public nint Data;
    }

    internal static readonly nint ApiTypeSwPtr = Marshal.StringToCoTaskMemUTF8("sw");
    internal static readonly nint SwFormatBgr0Ptr = Marshal.StringToCoTaskMemUTF8("bgr0");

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
    public static bool HasRenderApi => IsAvailable && RenderContextCreate is not null && RenderContextRender is not null;

    public static string ExpectedHardwareApi =>
        OperatingSystem.IsMacOS() ? "VideoToolbox" :
        OperatingSystem.IsWindows() ? "D3D11VA" :
        "VA-API";

    private static IEnumerable<string> CandidateLibraryPaths()
    {
        var baseDir = AppContext.BaseDirectory;
        if (OperatingSystem.IsMacOS())
        {
            var macFrameworks = Path.GetFullPath(Path.Combine(baseDir, "..", "Frameworks"));
            return
            [
                Path.Combine(baseDir, "libmpv.2.dylib"),
                Path.Combine(macFrameworks, "libmpv.2.dylib"),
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
    internal delegate nint MpvWaitEventDelegate(nint ctx, double timeout);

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
    internal delegate int MpvGetPropertyInt64Delegate(
        nint ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        int format,
        out long data);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void MpvRenderUpdateCallbackDelegate(nint callbackCtx);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvRenderContextCreateDelegate(
        out nint res,
        nint mpv,
        [In] MpvRenderParam[] parameters);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void MpvRenderContextSetUpdateCallbackDelegate(
        nint ctx,
        nint callback,
        nint callbackCtx);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate ulong MpvRenderContextUpdateDelegate(nint ctx);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MpvRenderContextRenderDelegate(
        nint ctx,
        [In] MpvRenderParam[] parameters);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void MpvRenderContextReportSwapDelegate(nint ctx);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void MpvRenderContextFreeDelegate(nint ctx);

    internal static MpvCreateDelegate? Create;
    internal static MpvInitializeDelegate? Initialize;
    internal static MpvTerminateDestroyDelegate? TerminateDestroy;
    internal static MpvWaitEventDelegate? WaitEvent;
    internal static MpvSetOptionStringDelegate? SetOptionString;
    internal static MpvSetPropertyStringDelegate? SetPropertyString;
    internal static MpvCommandStringDelegate? CommandString;
    internal static MpvGetPropertyDoubleDelegate? GetPropertyDouble;
    internal static MpvGetPropertyFlagDelegate? GetPropertyFlag;
    internal static MpvGetPropertyInt64Delegate? GetPropertyInt64;
    internal static MpvRenderContextCreateDelegate? RenderContextCreate;
    internal static MpvRenderContextSetUpdateCallbackDelegate? RenderContextSetUpdateCallback;
    internal static MpvRenderContextUpdateDelegate? RenderContextUpdate;
    internal static MpvRenderContextRenderDelegate? RenderContextRender;
    internal static MpvRenderContextReportSwapDelegate? RenderContextReportSwap;
    internal static MpvRenderContextFreeDelegate? RenderContextFree;

    private static void BindExports(nint handle)
    {
        Create = GetExport<MpvCreateDelegate>(handle, "mpv_create");
        Initialize = GetExport<MpvInitializeDelegate>(handle, "mpv_initialize");
        TerminateDestroy = GetExport<MpvTerminateDestroyDelegate>(handle, "mpv_terminate_destroy");
        WaitEvent = GetExport<MpvWaitEventDelegate>(handle, "mpv_wait_event");
        SetOptionString = GetExport<MpvSetOptionStringDelegate>(handle, "mpv_set_option_string");
        SetPropertyString = GetExport<MpvSetPropertyStringDelegate>(handle, "mpv_set_property_string");
        CommandString = GetExport<MpvCommandStringDelegate>(handle, "mpv_command_string");
        GetPropertyDouble = GetExport<MpvGetPropertyDoubleDelegate>(handle, "mpv_get_property");
        GetPropertyFlag = GetExport<MpvGetPropertyFlagDelegate>(handle, "mpv_get_property");
        GetPropertyInt64 = GetExport<MpvGetPropertyInt64Delegate>(handle, "mpv_get_property");

        RenderContextCreate = GetExport<MpvRenderContextCreateDelegate>(handle, "mpv_render_context_create");
        RenderContextSetUpdateCallback = GetExport<MpvRenderContextSetUpdateCallbackDelegate>(handle, "mpv_render_context_set_update_callback");
        RenderContextUpdate = GetExport<MpvRenderContextUpdateDelegate>(handle, "mpv_render_context_update");
        RenderContextRender = GetExport<MpvRenderContextRenderDelegate>(handle, "mpv_render_context_render");
        RenderContextReportSwap = GetExport<MpvRenderContextReportSwapDelegate>(handle, "mpv_render_context_report_swap");
        RenderContextFree = GetExport<MpvRenderContextFreeDelegate>(handle, "mpv_render_context_free");
    }

    private static T? GetExport<T>(nint handle, string symbol) where T : Delegate =>
        NativeLibrary.TryGetExport(handle, symbol, out var ptr)
            ? Marshal.GetDelegateForFunctionPointer<T>(ptr)
            : null;
}
