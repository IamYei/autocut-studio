using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using AutoCut.Core.Models;
using AutoCut.Core.Services;

namespace AutoCut.Media.Sidecar;

public sealed class SidecarOptions
{
    public string PythonExecutable { get; set; } = ResolveDefaultPython();
    public string RepositoryRoot { get; set; } = ResolveRepoRoot();

    private static string ResolveDefaultPython()
    {
        if (OperatingSystem.IsMacOS())
        {
            if (File.Exists("/opt/miniconda3/bin/python3"))
                return "/opt/miniconda3/bin/python3";
            if (File.Exists("/opt/homebrew/bin/python3"))
                return "/opt/homebrew/bin/python3";
            return "python3";
        }
        if (OperatingSystem.IsWindows())
        {
            // Prefer python on PATH; fallback to py launcher or common Windows install paths
            var localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            var candidates = new[]
            {
                "python",
                "python3",
                Path.Combine(localApp, "Programs", "Python", "Python313", "python.exe"),
                Path.Combine(localApp, "Programs", "Python", "Python312", "python.exe"),
                Path.Combine(localApp, "Programs", "Python", "Python311", "python.exe"),
                Path.Combine(localApp, "Programs", "Python", "Python310", "python.exe"),
            };
            foreach (var c in candidates)
            {
                if (c.Contains(Path.DirectorySeparatorChar))
                {
                    if (File.Exists(c)) return c;
                }
                else if (CanExecute(c))
                {
                    return c;
                }
            }
            return "python";
        }
        return "python3";
    }

    private static bool CanExecute(string exe)
    {
        try
        {
            using var p = Process.Start(new ProcessStartInfo
            {
                FileName = exe,
                Arguments = "--version",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            });
            if (p is null) return false;
            p.WaitForExit(1500);
            return p.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    private static string ResolveRepoRoot()
    {
        var baseDir = AppContext.BaseDirectory;
        var macResources = Path.GetFullPath(Path.Combine(baseDir, "..", "Resources"));
        if (File.Exists(Path.Combine(macResources, "autocut", "__main__.py")))
            return macResources;

        var dir = new DirectoryInfo(baseDir);
        while (dir is not null)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "autocut")) &&
                File.Exists(Path.Combine(dir.FullName, "autocut", "__main__.py")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return Environment.CurrentDirectory;
    }
}

public sealed record SidecarProcessResult(int ExitCode, string StdOut, string StdErr);

public sealed class SidecarException : InvalidOperationException
{
    public string FullDetails { get; }
    public int ExitCode { get; }

    public SidecarException(string summary, string fullDetails, int exitCode)
        : base(summary)
    {
        FullDetails = fullDetails;
        ExitCode = exitCode;
    }
}

public sealed record PipMirrorOption(string Id, string Label, string IndexUrl);

public sealed record PipInstallProgress(double Percent, string CurrentStep, string LogLine);

public sealed record EnvironmentCheckResult(
    bool PythonOk,
    string PythonVersion,
    bool FfmpegOk,
    bool FfprobeOk,
    bool SidecarFound,
    IReadOnlyList<string> MissingAiPackages,
    string Summary,
    string FullDetails)
{
    public bool CoreReady => PythonOk && FfmpegOk && FfprobeOk && SidecarFound;
    public bool FullAiReady => CoreReady && MissingAiPackages.Count == 0;
}

/// <summary>
/// Thin, process-safe bridge to the local Python autocut sidecar.
/// Uses argv arrays (safe for spaces and CJK/Hangul paths), streams JSONL
/// live progress without double-counting, cancels stale frame preview requests,
/// and surfaces actionable single-line error summaries alongside full stderr logs.
/// </summary>
public sealed class SidecarClient
{
    private static readonly Encoding Utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
    private readonly SidecarOptions _options;
    private long _previewGeneration;

    public SidecarClient(SidecarOptions? options = null)
    {
        _options = options ?? new SidecarOptions();
    }

    public SidecarOptions Options => _options;

    public static string ExtractReadableError(string stderr, int exitCode)
    {
        if (string.IsNullOrWhiteSpace(stderr))
            return $"Sidecar process exited with code {exitCode}.";

        var lines = stderr
            .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Select(l => l.Trim())
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .ToList();

        // Filter out noisy third-party urllib3/requests warnings to locate the real root exception line
        var meaningful = lines
            .Where(l => !l.Contains("RequestsDependencyWarning", StringComparison.OrdinalIgnoreCase) &&
                        !l.StartsWith("warnings.warn(", StringComparison.OrdinalIgnoreCase))
            .ToList();

        var last = meaningful.LastOrDefault() ?? lines.LastOrDefault() ?? $"Sidecar exited with code {exitCode}.";

        if (last.Contains("ModuleNotFoundError", StringComparison.OrdinalIgnoreCase))
            return $"{last} — Click 'Install AI Dependencies' in Source stage or run: pip install -r requirements.txt onnxruntime";
        if (last.Contains("No module named 'autocut'", StringComparison.OrdinalIgnoreCase))
            return "AutoCut Python sidecar folder ('autocut/') was not found next to the app executable.";
        if (last.Contains("ffmpeg", StringComparison.OrdinalIgnoreCase) || last.Contains("ffprobe", StringComparison.OrdinalIgnoreCase))
            return $"{last} — Ensure FFmpeg & FFprobe are installed and on PATH.";

        return last;
    }

    public async Task<EnvironmentCheckResult> CheckEnvironmentAsync(CancellationToken ct = default)
    {
        var sidecarFound = File.Exists(Path.Combine(_options.RepositoryRoot, "autocut", "__main__.py"));
        var probeScript =
            "import json, shutil, sys\n" +
            "pkgs = ['numpy', 'cv2', 'PIL', 'onnxruntime']\n" +
            "missing = []\n" +
            "for p in pkgs:\n" +
            "    try:\n" +
            "        __import__(p)\n" +
            "    except Exception:\n" +
            "        missing.append('opencv-python-headless' if p == 'cv2' else ('Pillow' if p == 'PIL' else p))\n" +
            "gpu_label = ''\n" +
            "hw_encoders = []\n" +
            "try:\n" +
            "    from autocut.media import active_hardware_decoder_label, list_verified_hardware_encoders\n" +
            "    gpu_label = active_hardware_decoder_label() or ''\n" +
            "    hw_encoders = list_verified_hardware_encoders() or []\n" +
            "except Exception:\n" +
            "    pass\n" +
            "print(json.dumps({\n" +
            "    'python': sys.version.split()[0],\n" +
            "    'executable': sys.executable,\n" +
            "    'ffmpeg': bool(shutil.which('ffmpeg')),\n" +
            "    'ffprobe': bool(shutil.which('ffprobe')),\n" +
            "    'missing': missing,\n" +
            "    'gpu_label': gpu_label,\n" +
            "    'hw_encoders': hw_encoders\n" +
            "}))\n";

        try
        {
            var res = await RunPythonRawAsync(["-c", probeScript], null, null, ct);
            if (res.ExitCode != 0 || string.IsNullOrWhiteSpace(res.StdOut))
            {
                var err = ExtractReadableError(res.StdErr, res.ExitCode);
                return new EnvironmentCheckResult(
                    false, "", false, false, sidecarFound,
                    ["numpy", "opencv-python-headless", "Pillow", "onnxruntime"],
                    $"Python check failed ({_options.PythonExecutable}): {err}",
                    $"Python: {_options.PythonExecutable}\nRepoRoot: {_options.RepositoryRoot}\nExitCode: {res.ExitCode}\nStdErr:\n{res.StdErr}");
            }

            using var doc = JsonDocument.Parse(res.StdOut);
            var root = doc.RootElement;
            var pyVer = root.TryGetProperty("python", out var pv) ? pv.GetString() ?? "" : "";
            var pyExe = root.TryGetProperty("executable", out var pe) ? pe.GetString() ?? _options.PythonExecutable : _options.PythonExecutable;
            var ffmpegOk = root.TryGetProperty("ffmpeg", out var ff) && ff.GetBoolean();
            var ffprobeOk = root.TryGetProperty("ffprobe", out var fp) && fp.GetBoolean();
            var missing = new List<string>();
            if (root.TryGetProperty("missing", out var mArr) && mArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in mArr.EnumerateArray())
                {
                    var name = el.GetString();
                    if (!string.IsNullOrWhiteSpace(name))
                        missing.Add(name);
                }
            }

            var gpuLabel = root.TryGetProperty("gpu_label", out var gl) ? gl.GetString() ?? "" : "";
            var hwEncoders = new List<string>();
            if (root.TryGetProperty("hw_encoders", out var hwArr) && hwArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in hwArr.EnumerateArray())
                {
                    var name = el.GetString();
                    if (!string.IsNullOrWhiteSpace(name))
                        hwEncoders.Add(name);
                }
            }

            var issues = new List<string>();
            if (!sidecarFound) issues.Add("autocut/ sidecar missing");
            if (!ffmpegOk || !ffprobeOk) issues.Add("FFmpeg/FFprobe not found on PATH");
            if (missing.Count > 0) issues.Add($"Optional AI/Collage packages missing: {string.Join(", ", missing)}");

            var gpuSuffix = hwEncoders.Count > 0
                ? $" · GPU: {(string.IsNullOrWhiteSpace(gpuLabel) ? string.Join(", ", hwEncoders) : gpuLabel)}"
                : (string.IsNullOrWhiteSpace(gpuLabel) ? "" : $" · GPU: {gpuLabel}");

            var summary = issues.Count == 0
                ? $"Environment Ready · Python {pyVer} · FFmpeg OK · AI ONNX Ready{gpuSuffix}"
                : $"{string.Join(" · ", issues)}{gpuSuffix}";

            var details =
                $"Python: {pyVer} ({pyExe})\n" +
                $"Sidecar Root: {_options.RepositoryRoot} (found={sidecarFound})\n" +
                $"FFmpeg on PATH: {ffmpegOk} | FFprobe on PATH: {ffprobeOk}\n" +
                $"Hardware GPU: {(string.IsNullOrWhiteSpace(gpuLabel) ? "CPU Fallback" : gpuLabel)}\n" +
                $"Verified GPU Encoders: {(hwEncoders.Count == 0 ? "None (CPU fallback)" : string.Join(", ", hwEncoders))}\n" +
                $"Missing AI/Collage Packages: {(missing.Count == 0 ? "None" : string.Join(", ", missing))}";

            return new EnvironmentCheckResult(true, pyVer, ffmpegOk, ffprobeOk, sidecarFound, missing, summary, details);
        }
        catch (Exception ex)
        {
            return new EnvironmentCheckResult(
                false, "", false, false, sidecarFound,
                ["numpy", "opencv-python-headless", "Pillow", "onnxruntime"],
                $"Python not found ({_options.PythonExecutable}): {ex.Message}",
                $"Failed to launch '{_options.PythonExecutable}'. Install Python 3.10+ and FFmpeg, or set the Python executable path.\n{ex}");
        }
    }

    public static readonly IReadOnlyList<PipMirrorOption> PipMirrors =
    [
        new("tsinghua", "清华 TUNA (推荐/中国大陆)", "https://pypi.tuna.tsinghua.edu.cn/simple"),
        new("aliyun", "阿里云镜像 (Aliyun)", "https://mirrors.aliyun.com/pypi/simple/"),
        new("tencent", "腾讯云镜像 (Tencent)", "https://mirrors.cloud.tencent.com/pypi/simple"),
        new("ustc", "中科大镜像 (USTC)", "https://pypi.mirrors.ustc.edu.cn/simple"),
        new("official", "PyPI 官方源 (Global)", "https://pypi.org/simple"),
    ];

    public async Task<SidecarProcessResult> InstallDependenciesAsync(
        string? indexUrl = null,
        Action<PipInstallProgress>? onProgress = null,
        CancellationToken ct = default)
    {
        var reqFile = Path.Combine(_options.RepositoryRoot, "requirements.txt");
        var args = new List<string> { "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off" };
        if (!string.IsNullOrWhiteSpace(indexUrl))
        {
            args.AddRange(["-i", indexUrl.Trim()]);
            if (Uri.TryCreate(indexUrl.Trim(), UriKind.Absolute, out var uri) && !string.IsNullOrWhiteSpace(uri.Host))
                args.AddRange(["--trusted-host", uri.Host]);
        }
        if (File.Exists(reqFile))
            args.AddRange(["-r", reqFile, "onnxruntime"]);
        else
            args.AddRange(["numpy", "opencv-python-headless", "Pillow", "onnxruntime"]);

        var psi = new ProcessStartInfo
        {
            FileName = _options.PythonExecutable,
            WorkingDirectory = Directory.Exists(_options.RepositoryRoot) ? _options.RepositoryRoot : Environment.CurrentDirectory,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        EnrichProcessPath(psi);
        foreach (var a in args)
            psi.ArgumentList.Add(a);

        using var process = new Process { StartInfo = psi };
        try
        {
            process.Start();
        }
        catch (Exception ex)
        {
            throw new SidecarException(
                $"Cannot start Python ('{_options.PythonExecutable}'): {ex.Message}",
                ex.ToString(),
                -1);
        }

        var stdoutBuf = new StringBuilder();
        var stderrBuf = new StringBuilder();
        double percent = 5;
        var sync = new object();

        void HandleLine(string line, bool isErr)
        {
            lock (sync)
            {
                if (isErr) stderrBuf.AppendLine(line);
                else stdoutBuf.AppendLine(line);

                var trimmed = line.Trim();
                if (string.IsNullOrEmpty(trimmed)) return;

                if (trimmed.StartsWith("Looking in indexes:", StringComparison.OrdinalIgnoreCase))
                    percent = Math.Max(percent, 10);
                else if (trimmed.StartsWith("Collecting ", StringComparison.OrdinalIgnoreCase))
                    percent = Math.Min(45, Math.Max(percent + 6, 15));
                else if (trimmed.StartsWith("Downloading ", StringComparison.OrdinalIgnoreCase))
                    percent = Math.Min(78, Math.Max(percent + 8, 35));
                else if (trimmed.StartsWith("Requirement already satisfied:", StringComparison.OrdinalIgnoreCase))
                    percent = Math.Min(75, percent + 5);
                else if (trimmed.StartsWith("Installing collected packages:", StringComparison.OrdinalIgnoreCase))
                    percent = Math.Max(percent, 84);
                else if (trimmed.StartsWith("Successfully installed", StringComparison.OrdinalIgnoreCase))
                    percent = 100;

                onProgress?.Invoke(new PipInstallProgress(percent, trimmed, trimmed));
            }
        }

        onProgress?.Invoke(new PipInstallProgress(5, $"pip install ({indexUrl ?? "default"})...", $"> {_options.PythonExecutable} {string.Join(' ', args)}"));

        var readOut = Task.Run(async () =>
        {
            while (await process.StandardOutput.ReadLineAsync(ct) is { } line)
                HandleLine(line, isErr: false);
        }, ct);

        var readErr = Task.Run(async () =>
        {
            while (await process.StandardError.ReadLineAsync(ct) is { } line)
                HandleLine(line, isErr: true);
        }, ct);

        try
        {
            await process.WaitForExitAsync(ct);
            await Task.WhenAll(readOut, readErr);
        }
        catch (OperationCanceledException)
        {
            try { if (!process.HasExited) process.Kill(entireProcessTree: true); } catch { }
            throw;
        }

        if (process.ExitCode == 0)
            onProgress?.Invoke(new PipInstallProgress(100, "Done", "Successfully completed."));

        return new SidecarProcessResult(process.ExitCode, stdoutBuf.ToString(), stderrBuf.ToString());
    }

    public async Task<JsonDocument> GetPresetsAsync(CancellationToken ct = default)
    {
        var res = await RunAutocutAsync(["presets"], null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> InspectAsync(string sourcePath, string workDir, int? videoStream = null, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.Add("inspect");
        args.Add(sourcePath);
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> ListRecordXJobsAsync(string serverUrl, CancellationToken ct = default)
    {
        var args = new List<string> { "recordx-list", "--server", serverUrl };
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> SyncRecordXSnapshotAsync(
        string serverUrl,
        string jobId,
        string destPath,
        string? node = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "recordx-sync", jobId, destPath, "--server", serverUrl };
        if (!string.IsNullOrWhiteSpace(node) && !string.Equals(node, "local", StringComparison.OrdinalIgnoreCase))
            args.AddRange(["--node", node]);
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> AnalyzeAsync(
        string sourcePath,
        string workDir,
        string programPreset = "auto",
        string visionBackend = "auto",
        string audioBackend = "auto",
        string ocrBackend = "auto",
        string? speechModel = null,
        string? performanceReferences = null,
        bool mergeReferences = false,
        Action<ProgressEvent>? onProgress = null,
        int? videoStream = null,
        string? faceLibraryPath = null,
        CancellationToken ct = default)
    {
        Directory.CreateDirectory(workDir);
        var progressPath = Path.Combine(workDir, $"progress-analyze-{DateTime.UtcNow:yyyyMMddHHmmssfff}.jsonl");
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange([
            "analyze", sourcePath,
            "--program-preset", programPreset,
            "--vision-backend", visionBackend,
            "--audio-backend", audioBackend,
            "--ocr-backend", ocrBackend,
            "--progress-jsonl", progressPath
        ]);
        if (!string.IsNullOrWhiteSpace(speechModel))
            args.AddRange(["--speech-model", speechModel]);
        if (!string.IsNullOrWhiteSpace(performanceReferences))
            args.AddRange(["--performance-references", performanceReferences]);
        if (mergeReferences)
            args.Add("--merge-references");
        if (!string.IsNullOrWhiteSpace(faceLibraryPath) && File.Exists(faceLibraryPath))
            args.AddRange(["--face-library", faceLibraryPath]);

        var res = await RunAutocutAsync(args, progressPath, onProgress, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> DraftAsync(string sourcePath, string workDir, bool manual = false, int? videoStream = null, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.Add("draft");
        args.Add(sourcePath);
        if (manual)
            args.Add("--manual");
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<(byte[] PngBytes, int Frame, double Seconds)?> PreviewFrameAsync(
        string sourcePath,
        string workDir,
        int frame,
        int width = 960,
        bool deinterlace = true,
        int? videoStream = null,
        CancellationToken ct = default)
    {
        var myGen = Interlocked.Increment(ref _previewGeneration);
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange(["preview", sourcePath, frame.ToString(CultureInfo.InvariantCulture), "--width", width.ToString(CultureInfo.InvariantCulture)]);
        if (!deinterlace)
            args.Add("--keep-fields");

        var res = await RunAutocutAsync(args, null, null, ct);
        if (Volatile.Read(ref _previewGeneration) != myGen)
            return null; // Superseded by a newer scrub request

        using var doc = ParseJsonOrThrow(res);
        var root = doc.RootElement;
        var b64 = root.GetProperty("image_base64").GetString() ?? "";
        var outFrame = root.GetProperty("frame").GetInt32();
        var secs = root.GetProperty("seconds").GetDouble();
        return (Convert.FromBase64String(b64), outFrame, secs);
    }

    public async Task<double[]> WaveformAsync(string sourcePath, string workDir, int bins = 1200, int? videoStream = null, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange(["waveform", sourcePath, "--bins", bins.ToString(CultureInfo.InvariantCulture)]);
        var res = await RunAutocutAsync(args, null, null, ct);
        using var doc = ParseJsonOrThrow(res);
        return doc.RootElement.GetProperty("peaks").EnumerateArray().Select(x => x.GetDouble()).ToArray();
    }

    public async Task<List<FilmstripTile>> FilmstripAsync(string sourcePath, string workDir, int count = 24, int width = 240, int? videoStream = null, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange(["filmstrip", sourcePath, "--count", count.ToString(CultureInfo.InvariantCulture), "--width", width.ToString(CultureInfo.InvariantCulture)]);
        var res = await RunAutocutAsync(args, null, null, ct);
        using var doc = ParseJsonOrThrow(res);
        return JsonSerializer.Deserialize(
            doc.RootElement.GetProperty("tiles").GetRawText(), AutoCutJsonContext.Default.ListFilmstripTile) ?? new();
    }

    public async Task<int> FrameAtSecondsAsync(string sourcePath, string workDir, double seconds, int? videoStream = null, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange(["frame-at", sourcePath, seconds.ToString("F6", CultureInfo.InvariantCulture)]);
        var res = await RunAutocutAsync(args, null, null, ct);
        using var doc = ParseJsonOrThrow(res);
        return doc.RootElement.GetProperty("frame").GetInt32();
    }

    public async Task<string> ReviewAndSaveAsync(
        string sourcePath,
        string workDir,
        IReadOnlyList<SegmentItem> segments,
        string? broadcastPrefix = null,
        int? videoStream = null,
        CancellationToken ct = default)
    {
        Directory.CreateDirectory(workDir);
        var editsPath = Path.Combine(workDir, "edits-latest.json");
        var reviewedPath = Path.Combine(workDir, "reviewed-latest.json");
        await File.WriteAllTextAsync(editsPath, JsonSerializer.Serialize(segments.ToList(), AutoCutJsonContext.Default.ListSegmentItem), Utf8NoBom, ct);

        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange(["review", sourcePath, editsPath]);
        if (!string.IsNullOrWhiteSpace(broadcastPrefix))
            args.AddRange(["--broadcast-prefix", broadcastPrefix]);

        var res = await RunAutocutAsync(args, null, null, ct);
        using var _ = ParseJsonOrThrow(res);
        await File.WriteAllTextAsync(reviewedPath, res.StdOut, Utf8NoBom, ct);
        return reviewedPath;
    }

    public async Task<List<ExportPlanJob>> PlanAsync(
        string sourcePath,
        string workDir,
        string reviewedManifestPath,
        string outputDir,
        IEnumerable<string> kinds,
        IEnumerable<string>? clipIds,
        string codec,
        string audioCodec,
        IReadOnlyList<int>? audioStreams,
        bool noAudio,
        string unit = "segment",
        string? filenameTemplate = null,
        string? dateOverride = null,
        string? releaseTag = null,
        int? videoStream = null,
        string container = "auto",
        CancellationToken ct = default)
    {
        var args = BuildExportArgs("plan", sourcePath, workDir, reviewedManifestPath, outputDir, kinds, clipIds,
            codec, audioCodec, audioStreams, noAudio, unit, filenameTemplate, dateOverride, releaseTag,
            false, "4x4", "studio-dark", videoStream, container);
        var res = await RunAutocutAsync(args, null, null, ct);
        using var doc = ParseJsonOrThrow(res);
        return JsonSerializer.Deserialize(
            doc.RootElement.GetProperty("jobs").GetRawText(), AutoCutJsonContext.Default.ListExportPlanJob) ?? new();
    }

    public async Task<JsonDocument> ExportClipAsync(
        string sourcePath,
        string workDir,
        string reviewedManifestPath,
        string outputDir,
        string kind,
        string clipId,
        string codec,
        string audioCodec,
        IReadOnlyList<int>? audioStreams,
        bool noAudio,
        string unit = "segment",
        string? filenameTemplate = null,
        string? dateOverride = null,
        string? releaseTag = null,
        bool generateCollage = false,
        string collageGrid = "4x4",
        string collageTheme = "studio-dark",
        int? videoStream = null,
        string container = "auto",
        Action<ExportProgressUpdate>? onExportProgress = null,
        CancellationToken ct = default)
    {
        var args = BuildExportArgs("export", sourcePath, workDir, reviewedManifestPath, outputDir, [kind], [clipId],
            codec, audioCodec, audioStreams, noAudio, unit, filenameTemplate, dateOverride, releaseTag,
            generateCollage, collageGrid, collageTheme, videoStream, container);
        string? progressPath = null;
        Action<ProgressEvent>? progressAdapter = null;
        if (onExportProgress is not null)
        {
            Directory.CreateDirectory(workDir);
            progressPath = Path.Combine(workDir, $"progress-export-{DateTime.UtcNow:yyyyMMddHHmmssfff}-{Guid.NewGuid().ToString("N")[..6]}.jsonl");
            args.AddRange(["--progress-jsonl", progressPath]);
            progressAdapter = ev =>
            {
                if (TryParseExportProgress(ev.RawJson, out var update))
                    onExportProgress(update);
            };
        }
        try
        {
            var res = await RunAutocutAsync(args, progressPath, progressAdapter, ct);
            return ParseJsonOrThrow(res);
        }
        finally
        {
            if (progressPath is not null)
            {
                try { File.Delete(progressPath); } catch { }
            }
        }
    }

    public async Task<JsonDocument> MergeExportAsync(
        string sourcePath,
        string workDir,
        string reviewedManifestPath,
        string outputDir,
        IReadOnlyList<string> clipIds,
        string mergeLabel,
        string codec,
        string audioCodec,
        IReadOnlyList<int>? audioStreams,
        bool noAudio,
        string? filenameTemplate = null,
        string? dateOverride = null,
        string? releaseTag = null,
        bool generateCollage = false,
        string collageGrid = "4x4",
        string collageTheme = "studio-dark",
        int? videoStream = null,
        string container = "auto",
        Action<ExportProgressUpdate>? onExportProgress = null,
        CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange([
            "merge-export", sourcePath, reviewedManifestPath, outputDir,
            "--label", string.IsNullOrWhiteSpace(mergeLabel) ? "MC Cut" : mergeLabel,
            "--codec", codec,
            "--audio-codec", audioCodec,
            "--container", string.IsNullOrWhiteSpace(container) ? "auto" : container
        ]);
        foreach (var c in clipIds)
            args.AddRange(["--clip", c]);
        if (noAudio)
        {
            args.Add("--no-audio");
        }
        else if (audioStreams is { Count: > 0 })
        {
            foreach (var s in audioStreams)
                args.AddRange(["--audio-stream", s.ToString(CultureInfo.InvariantCulture)]);
        }
        if (!string.IsNullOrWhiteSpace(filenameTemplate))
            args.AddRange(["--filename-template", filenameTemplate]);
        if (!string.IsNullOrWhiteSpace(dateOverride))
            args.AddRange(["--date", dateOverride]);
        if (!string.IsNullOrWhiteSpace(releaseTag))
            args.AddRange(["--release-tag", releaseTag]);
        if (generateCollage)
            args.AddRange(["--collage", "--collage-grid", collageGrid, "--collage-theme", collageTheme]);

        string? progressPath = null;
        Action<ProgressEvent>? progressAdapter = null;
        if (onExportProgress is not null)
        {
            Directory.CreateDirectory(workDir);
            progressPath = Path.Combine(workDir, $"progress-merge-{DateTime.UtcNow:yyyyMMddHHmmssfff}-{Guid.NewGuid().ToString("N")[..6]}.jsonl");
            args.AddRange(["--progress-jsonl", progressPath]);
            progressAdapter = ev =>
            {
                if (TryParseExportProgress(ev.RawJson, out var update))
                    onExportProgress(update);
            };
        }
        try
        {
            var res = await RunAutocutAsync(args, progressPath, progressAdapter, ct);
            return ParseJsonOrThrow(res);
        }
        finally
        {
            if (progressPath is not null)
            {
                try { File.Delete(progressPath); } catch { }
            }
        }
    }

    public async Task<JsonDocument> AutoExportAsync(
        string sourcePath,
        string workDir,
        string outputDir,
        IEnumerable<string> kinds,
        string programPreset,
        string codec,
        string audioCodec,
        string? filenameTemplate = null,
        string? releaseTag = null,
        bool generateCollages = true,
        string collageGrid = "4x4",
        string collageTheme = "studio-dark",
        Action<ProgressEvent>? onProgress = null,
        int? videoStream = null,
        string container = "auto",
        CancellationToken ct = default)
    {
        Directory.CreateDirectory(workDir);
        var progressPath = Path.Combine(workDir, $"progress-auto-{DateTime.UtcNow:yyyyMMddHHmmssfff}.jsonl");
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange([
            "auto", sourcePath, outputDir,
            "--program-preset", programPreset,
            "--codec", codec,
            "--audio-codec", audioCodec,
            "--container", string.IsNullOrWhiteSpace(container) ? "auto" : container,
            "--progress-jsonl", progressPath
        ]);
        foreach (var k in kinds)
            args.AddRange(["--kind", k]);
        if (!string.IsNullOrWhiteSpace(filenameTemplate))
            args.AddRange(["--filename-template", filenameTemplate]);
        if (!string.IsNullOrWhiteSpace(releaseTag))
            args.AddRange(["--release-tag", releaseTag]);
        if (generateCollages)
            args.AddRange(["--collage", "--collage-grid", collageGrid, "--collage-theme", collageTheme]);

        var res = await RunAutocutAsync(args, progressPath, onProgress, ct);
        if (!string.IsNullOrWhiteSpace(res.StdOut) && res.StdOut.TrimStart().StartsWith('{'))
            return JsonDocument.Parse(res.StdOut);
        throw new SidecarException(ExtractReadableError(res.StdErr, res.ExitCode), res.StdErr, res.ExitCode);
    }

    public async Task<JsonDocument> GenerateCollageAsync(
        string sourcePath,
        string workDir,
        string outputImagePath,
        CollageSettings settings,
        string? title = null,
        string? artist = null,
        string? subtitle = null,
        CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, null);
        args.AddRange([
            "collage", sourcePath, outputImagePath,
            "--grid", settings.Grid,
            "--tile-width", settings.TileWidth.ToString(CultureInfo.InvariantCulture),
            "--theme", settings.Theme
        ]);
        if (!string.IsNullOrWhiteSpace(title)) args.AddRange(["--title", title]);
        if (!string.IsNullOrWhiteSpace(artist)) args.AddRange(["--artist", artist]);
        if (!string.IsNullOrWhiteSpace(subtitle)) args.AddRange(["--subtitle", subtitle]);
        if (!settings.ShowTimestamps) args.Add("--no-timestamps");
        if (!settings.ShowHeader) args.Add("--no-header");
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> ExportMetadataSidecarAsync(
        string sourcePath, string workDir, string reviewedManifestPath, string destinationPath, string format, CancellationToken ct = default)
    {
        var normalized = string.Equals(format, "xml", StringComparison.OrdinalIgnoreCase) ? "chapters-xml" : format;
        var args = BuildGlobalArgs(workDir, null);
        args.AddRange(["export-metadata", sourcePath, reviewedManifestPath, destinationPath, "--format", normalized]);
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> ReconcileSetlistAsync(
        string sourcePath, string workDir, string reviewedManifestPath, string setlistCsvPath, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, null);
        args.AddRange(["reconcile-setlist", sourcePath, reviewedManifestPath, setlistCsvPath]);
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> SaveAudioReferenceAsync(
        string sourcePath, string workDir, string reviewedManifestPath, string clipId, string targetDir, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, null);
        args.AddRange(["reference", sourcePath, reviewedManifestPath, targetDir, "--clip", clipId]);
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> ExportTrainingDatasetAsync(
        string sourcePath, string workDir, string reviewedManifestPath, string targetDir, int samplesPerSegment = 5, CancellationToken ct = default)
    {
        var args = BuildGlobalArgs(workDir, null);
        args.AddRange(["export-dataset", sourcePath, reviewedManifestPath, targetDir, "--samples-per-segment", samplesPerSegment.ToString(CultureInfo.InvariantCulture)]);
        var res = await RunAutocutAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    public async Task<JsonDocument> RunFaceCliAsync(IEnumerable<string> cliArgs, CancellationToken ct = default)
    {
        var args = new List<string> { "-m", "autocut.faces" };
        args.AddRange(cliArgs);
        var res = await RunPythonRawAsync(args, null, null, ct);
        return ParseJsonOrThrow(res);
    }

    private static List<string> BuildGlobalArgs(string workDir, int? videoStream)
    {
        var list = new List<string> { "--work", workDir };
        if (videoStream.HasValue)
            list.AddRange(["--video-stream", videoStream.Value.ToString(CultureInfo.InvariantCulture)]);
        return list;
    }

    private static List<string> BuildExportArgs(
        string verb, string sourcePath, string workDir, string reviewedManifestPath, string outputDir,
        IEnumerable<string> kinds, IEnumerable<string>? clipIds, string codec, string audioCodec,
        IReadOnlyList<int>? audioStreams, bool noAudio, string unit, string? filenameTemplate,
        string? dateOverride, string? releaseTag, bool generateCollage, string collageGrid, string collageTheme,
        int? videoStream, string container)
    {
        var args = BuildGlobalArgs(workDir, videoStream);
        args.AddRange([
            verb, sourcePath, reviewedManifestPath, outputDir,
            "--unit", unit,
            "--codec", codec,
            "--audio-codec", audioCodec,
            "--container", string.IsNullOrWhiteSpace(container) ? "auto" : container
        ]);
        foreach (var k in kinds)
            args.AddRange(["--kind", k]);
        if (clipIds is not null)
        {
            foreach (var c in clipIds)
                args.AddRange(["--clip", c]);
        }
        if (noAudio)
        {
            args.Add("--no-audio");
        }
        else if (audioStreams is { Count: > 0 })
        {
            foreach (var s in audioStreams)
                args.AddRange(["--audio-stream", s.ToString(CultureInfo.InvariantCulture)]);
        }
        if (!string.IsNullOrWhiteSpace(filenameTemplate))
            args.AddRange(["--filename-template", filenameTemplate]);
        if (!string.IsNullOrWhiteSpace(dateOverride))
            args.AddRange(["--date", dateOverride]);
        if (!string.IsNullOrWhiteSpace(releaseTag))
            args.AddRange(["--release-tag", releaseTag]);
        if (verb == "export" && generateCollage)
            args.AddRange(["--collage", "--collage-grid", collageGrid, "--collage-theme", collageTheme]);
        return args;
    }

    private Task<SidecarProcessResult> RunAutocutAsync(
        IEnumerable<string> autocutArgs,
        string? progressJsonlPath,
        Action<ProgressEvent>? onProgress,
        CancellationToken ct)
    {
        var args = new List<string> { "-m", "autocut" };
        args.AddRange(autocutArgs);
        return RunPythonRawAsync(args, progressJsonlPath, onProgress, ct);
    }

    private async Task<SidecarProcessResult> RunPythonRawAsync(
        IReadOnlyList<string> pythonArgs,
        string? progressJsonlPath,
        Action<ProgressEvent>? onProgress,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = _options.PythonExecutable,
            WorkingDirectory = Directory.Exists(_options.RepositoryRoot) ? _options.RepositoryRoot : Environment.CurrentDirectory,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        EnrichProcessPath(psi);
        foreach (var arg in pythonArgs)
            psi.ArgumentList.Add(arg);

        using var process = new Process { StartInfo = psi };
        try
        {
            process.Start();
        }
        catch (Exception ex)
        {
            throw new SidecarException(
                $"Cannot start Python ('{_options.PythonExecutable}'): {ex.Message}",
                ex.ToString(),
                -1);
        }

        using var tailCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var tailCursor = new TailCursor();
        Task? tailTask = null;
        if (!string.IsNullOrWhiteSpace(progressJsonlPath) && onProgress is not null)
            tailTask = TailJsonlAsync(progressJsonlPath, tailCursor, onProgress, tailCts.Token);

        var stdoutTask = process.StandardOutput.ReadToEndAsync();
        var stderrTask = process.StandardError.ReadToEndAsync();

        try
        {
            await process.WaitForExitAsync(ct);
        }
        catch (OperationCanceledException)
        {
            try
            {
                if (!process.HasExited)
                    process.Kill(entireProcessTree: true);
            }
            catch
            {
                try
                {
                    if (!process.HasExited)
                        process.Kill();
                }
                catch { }
            }
            try
            {
                using var exitTimeout = new CancellationTokenSource(1000);
                await process.WaitForExitAsync(exitTimeout.Token);
            }
            catch { }
            try
            {
                await Task.WhenAll(stdoutTask, stderrTask).WaitAsync(TimeSpan.FromMilliseconds(500));
            }
            catch { }
            throw;
        }
        finally
        {
            tailCts.Cancel();
            if (tailTask is not null)
            {
                try { await tailTask; } catch { }
            }
        }

        if (!string.IsNullOrWhiteSpace(progressJsonlPath) && onProgress is not null && File.Exists(progressJsonlPath))
            await DrainJsonlTailAsync(progressJsonlPath, tailCursor, onProgress);

        return new SidecarProcessResult(process.ExitCode, await stdoutTask, await stderrTask);
    }

    private void EnrichProcessPath(ProcessStartInfo psi)
    {
        var sep = Path.PathSeparator;
        var current = psi.Environment.TryGetValue("PATH", out var existingPath) && !string.IsNullOrEmpty(existingPath)
            ? existingPath
            : Environment.GetEnvironmentVariable("PATH") ?? "";
        var parts = current.Split(sep, StringSplitOptions.RemoveEmptyEntries).ToList();
        var seen = new HashSet<string>(parts, OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

        var extra = new List<string>
        {
            Path.Combine(AppContext.BaseDirectory, "bin"),
            AppContext.BaseDirectory,
            Path.Combine(_options.RepositoryRoot, "bin"),
            _options.RepositoryRoot
        };

        if (OperatingSystem.IsMacOS())
        {
            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            extra.AddRange([
                "/opt/homebrew/bin",
                "/opt/homebrew/sbin",
                "/usr/local/bin",
                "/opt/miniconda3/bin",
                "/opt/local/bin",
                Path.Combine(home, ".local", "bin")
            ]);
        }
        else if (OperatingSystem.IsWindows())
        {
            var localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            extra.AddRange([
                @"C:\ffmpeg\bin",
                @"C:\Program Files\ffmpeg\bin",
                @"C:\ProgramData\chocolatey\bin",
                Path.Combine(localApp, "Microsoft", "WinGet", "Links"),
                Path.Combine(home, "scoop", "shims")
            ]);
        }
        else
        {
            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            extra.AddRange(["/usr/local/bin", "/usr/bin", Path.Combine(home, ".local", "bin")]);
        }

        var prepended = new List<string>();
        foreach (var dir in extra)
        {
            if (!string.IsNullOrWhiteSpace(dir) && Directory.Exists(dir) && seen.Add(dir))
                prepended.Add(dir);
        }

        if (prepended.Count > 0)
            psi.Environment["PATH"] = string.Join(sep, prepended.Concat(parts));
    }

    private sealed class TailCursor
    {
        public long Position;
    }

    private static bool TryParseExportProgress(string rawJson, out ExportProgressUpdate update)
    {
        update = default!;
        try
        {
            using var doc = JsonDocument.Parse(rawJson);
            var root = doc.RootElement;
            var phase = root.TryGetProperty("phase", out var ph) ? ph.GetString() : null;
            var stage = root.TryGetProperty("stage", out var st) ? st.GetString() : null;
            if (!string.Equals(phase, "export_progress", StringComparison.OrdinalIgnoreCase) &&
                !string.Equals(stage, "export_progress", StringComparison.OrdinalIgnoreCase))
                return false;

            var pct = root.TryGetProperty("percent", out var pEl) && pEl.TryGetDouble(out var p) ? p : 0;
            var speed = root.TryGetProperty("speed", out var spEl) ? (spEl.ValueKind == JsonValueKind.String ? spEl.GetString() ?? "" : $"{spEl.GetDouble():F1}x") : "";
            double? eta = root.TryGetProperty("eta_seconds", out var eEl) && eEl.TryGetDouble(out var eVal)
                ? eVal
                : (root.TryGetProperty("eta", out var e2El) && e2El.TryGetDouble(out var e2Val) ? e2Val : null);
            int? frame = root.TryGetProperty("frame", out var fEl) && fEl.TryGetInt32(out var fVal) ? fVal : null;
            update = new ExportProgressUpdate(pct, speed, eta, frame);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static async Task TailJsonlAsync(string path, TailCursor cursor, Action<ProgressEvent> onProgress, CancellationToken ct)
    {
        cursor.Position = 0;
        while (!ct.IsCancellationRequested)
        {
            await DrainJsonlTailAsync(path, cursor, onProgress);
            try { await Task.Delay(120, ct); } catch (OperationCanceledException) { break; }
        }
    }

    private static async Task DrainJsonlTailAsync(string path, TailCursor cursor, Action<ProgressEvent> onProgress)
    {
        if (!File.Exists(path))
            return;

        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            if (cursor.Position > fs.Length)
                cursor.Position = 0;
            fs.Seek(cursor.Position, SeekOrigin.Begin);
            using var reader = new StreamReader(fs, Encoding.UTF8);
            while (await reader.ReadLineAsync() is { } line)
            {
                if (string.IsNullOrWhiteSpace(line))
                    continue;
                cursor.Position = fs.Position;
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    onProgress(new ProgressEvent
                    {
                        Phase = root.TryGetProperty("phase", out var p) ? p.GetString() ?? "" : "",
                        Status = root.TryGetProperty("status", out var s) ? s.GetString() ?? "" : "",
                        RunSeconds = root.TryGetProperty("run_seconds", out var r) && r.TryGetDouble(out var sec) ? sec : 0,
                        RawJson = line
                    });
                }
                catch { /* ignore malformed partial line */ }
            }
        }
        catch { /* file locked briefly */ }
    }

    private static JsonDocument ParseJsonOrThrow(SidecarProcessResult result)
    {
        if (result.ExitCode != 0)
        {
            throw new SidecarException(
                ExtractReadableError(result.StdErr, result.ExitCode),
                string.IsNullOrWhiteSpace(result.StdErr) ? result.StdOut : result.StdErr.Trim(),
                result.ExitCode);
        }

        try
        {
            return JsonDocument.Parse(result.StdOut);
        }
        catch (Exception ex)
        {
            throw new SidecarException(
                $"Invalid JSON from sidecar: {ex.Message}",
                $"StdOut:\n{result.StdOut}\n\nStdErr:\n{result.StdErr}",
                result.ExitCode);
        }
    }
}
