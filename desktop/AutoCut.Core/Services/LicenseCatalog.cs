namespace AutoCut.Core.Services;

public sealed record LicenseEntry(
    string Component,
    string License,
    string Scope,
    string Notes);

public static class LicenseCatalog
{
    public static IReadOnlyList<LicenseEntry> All { get; } =
    [
        new("AutoCut Studio", "MIT", "Application & Sidecar", "Copyright (c) 2026 AutoCut Contributors."),
        new("Avalonia UI", "MIT", "Desktop UI Framework", "Cross-platform Skia UI framework (Windows, macOS, Linux)."),
        new("CommunityToolkit.Mvvm", "MIT", "MVVM Layer", "Observable properties and async relay commands."),
        new("libmpv", "LGPL v2.1+ (when built LGPL)", "Hardware Video Playback", "Loaded dynamically at runtime (VideoToolbox / D3D11VA / VA-API). Gracefully falls back to exact source-frame preview when absent."),
        new("FFmpeg / FFprobe", "LGPL v2.1+ / Optional GPL CLI", "Media Engine", "Invoked across external process boundary; bundle LGPL build for public release or follow separate-binary GPL notices."),
        new("ONNX Runtime", "MIT", "AI Inference", "Cross-platform CPU / CoreML / CUDA inference engine."),
        new("YAMNet (AudioSet)", "Apache-2.0", "Audio Classification Model", "Google TensorFlow Models weights; see programs/YAMNet-LICENSE.txt."),
        new("PP-OCRv4 (RapidOCR)", "Apache-2.0", "Korean / English OCR", "PaddleOCR / RapidOCR ONNX models; see programs/PP-OCR-LICENSE.txt."),
        new("OpenCV & Pillow & NumPy", "Apache-2.0 / HPND / BSD-3", "Python Sidecar", "Image processing, collage rendering, and numeric utilities."),
        new("YuNet & SFace (Optional)", "MIT / Apache-2.0", "Optional Face Library", "User-supplied OpenCV Zoo models stored locally offline.")
    ];
}
