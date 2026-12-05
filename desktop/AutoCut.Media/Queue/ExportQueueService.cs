using System.Diagnostics;
using AutoCut.Core.Models;
using AutoCut.Media.Sidecar;

namespace AutoCut.Media.Queue;

/// <summary>
/// Per-item sequential export queue with persistence hooks, crash recovery,
/// cancellation, and selective retry of failed jobs without re-running completed items.
/// </summary>
public sealed class ExportQueueService
{
    private readonly SidecarClient _sidecar;
    private readonly object _ctsLock = new();
    private CancellationTokenSource? _runCts;

    public ExportQueueService(SidecarClient sidecar)
    {
        _sidecar = sidecar;
    }

    public bool IsRunning
    {
        get
        {
            lock (_ctsLock)
            {
                return _runCts is { IsCancellationRequested: false };
            }
        }
    }

    public event Action<ExportQueueItem>? ItemUpdated;
    public event Action? QueueChanged;

    public void CancelCurrentRun()
    {
        CancellationTokenSource? cts;
        lock (_ctsLock)
        {
            cts = _runCts;
        }
        if (cts is null)
            return;
        try
        {
            cts.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    public async Task RunPendingAsync(
        ProjectDocument project,
        IReadOnlyList<ExportQueueItem> queue,
        Action persistProject)
    {
        CancellationTokenSource cts;
        lock (_ctsLock)
        {
            if (_runCts is { IsCancellationRequested: false })
                return;
            cts = new CancellationTokenSource();
            _runCts = cts;
        }
        var ct = cts.Token;

        try
        {
            var reviewedCache = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var item in queue)
            {
                if (item.Status is not (ExportTaskStatus.Queued or ExportTaskStatus.Interrupted))
                    continue;
                if (ct.IsCancellationRequested)
                {
                    item.Status = ExportTaskStatus.Cancelled;
                    item.ErrorMessage = "Cancelled by user.";
                    ItemUpdated?.Invoke(item);
                    continue;
                }

                await ExecuteSingleItemAsync(project, item, reviewedCache, ct);
                persistProject();
            }
        }
        finally
        {
            lock (_ctsLock)
            {
                if (ReferenceEquals(_runCts, cts))
                    _runCts = null;
            }
            cts.Dispose();
            QueueChanged?.Invoke();
        }
    }

    public async Task RetryItemAsync(ProjectDocument project, ExportQueueItem item, Action persistProject)
    {
        item.Status = ExportTaskStatus.Queued;
        item.ErrorMessage = null;
        ItemUpdated?.Invoke(item);
        await RunPendingAsync(project, [item], persistProject);
    }

    public async Task RetryFailedAsync(ProjectDocument project, IReadOnlyList<ExportQueueItem> failedItems, Action persistProject)
    {
        if (failedItems.Count == 0)
            return;
        foreach (var item in failedItems)
        {
            if (item.Status is ExportTaskStatus.Failed or ExportTaskStatus.Cancelled or ExportTaskStatus.Interrupted)
            {
                item.Status = ExportTaskStatus.Queued;
                item.ErrorMessage = null;
                ItemUpdated?.Invoke(item);
            }
        }
        await RunPendingAsync(project, failedItems, persistProject);
    }

    private async Task ExecuteSingleItemAsync(
        ProjectDocument project,
        ExportQueueItem item,
        Dictionary<string, string> reviewedCache,
        CancellationToken ct)
    {
        var source = project.Sources.FirstOrDefault(s => s.Id == item.SourceId);
        if (source is null)
        {
            item.Status = ExportTaskStatus.Failed;
            item.ErrorMessage = "Associated source not found in project.";
            ItemUpdated?.Invoke(item);
            return;
        }

        if (!File.Exists(item.SourcePath))
        {
            item.Status = ExportTaskStatus.Failed;
            item.ErrorMessage = $"Source file missing or drive disconnected: {item.SourcePath}";
            ItemUpdated?.Invoke(item);
            return;
        }

        item.Status = ExportTaskStatus.Running;
        item.ErrorMessage = null;
        item.ProgressPercent = 0;
        item.SpeedText = "";
        item.EtaText = "";
        ItemUpdated?.Invoke(item);

        var sw = Stopwatch.StartNew();
        try
        {
            if (!reviewedCache.TryGetValue(source.Id, out var reviewedPath) || !File.Exists(reviewedPath))
            {
                reviewedPath = await _sidecar.ReviewAndSaveAsync(
                    source.FilePath, source.WorkspaceDir, source.Segments, source.BroadcastPrefix, source.VideoStreamIndex, ct);
                reviewedCache[source.Id] = reviewedPath;
            }

            void HandleExportProgress(ExportProgressUpdate upd)
            {
                item.ProgressPercent = upd.Percent;
                item.SpeedText = upd.SpeedText;
                item.EtaText = upd.EtaSeconds is { } eta && double.IsFinite(eta) && eta >= 0
                    ? TimeSpan.FromSeconds(Math.Clamp(eta, 0, 86400)).ToString(@"mm\:ss")
                    : "";
                if (upd.Frame is { } fr && fr > 0)
                    item.DecodedFrames = fr;
            }

            var outDir = Path.GetDirectoryName(item.OutputPath) ?? project.OutputDirectory;
            if (item.IsMerged && item.MergedClipIds.Count > 0)
            {
                using var result = await _sidecar.MergeExportAsync(
                    source.FilePath,
                    source.WorkspaceDir,
                    reviewedPath,
                    outDir,
                    item.MergedClipIds,
                    item.MergeLabel,
                    item.Codec,
                    item.AudioCodec,
                    item.AudioStreams,
                    source.NoAudio,
                    item.FilenameTemplate,
                    item.DateOverride,
                    item.ReleaseTag,
                    item.GenerateCollage,
                    item.CollageGrid,
                    item.CollageTheme,
                    source.VideoStreamIndex,
                    item.Container,
                    HandleExportProgress,
                    ct);

                var root = result.RootElement;
                if (root.TryGetProperty("output", out var outEl))
                    item.OutputPath = outEl.GetString() ?? item.OutputPath;
                if (root.TryGetProperty("decoded_frames", out var df) && df.TryGetInt32(out var frames))
                    item.DecodedFrames = frames;
                if (root.TryGetProperty("collage", out var colEl))
                    item.CollagePath = colEl.GetString();
            }
            else
            {
                using var result = await _sidecar.ExportClipAsync(
                    source.FilePath,
                    source.WorkspaceDir,
                    reviewedPath,
                    outDir,
                    item.Kind,
                    item.ClipId,
                    item.Codec,
                    item.AudioCodec,
                    item.AudioStreams,
                    source.NoAudio,
                    item.Unit,
                    item.FilenameTemplate,
                    item.DateOverride,
                    item.ReleaseTag,
                    item.GenerateCollage,
                    item.CollageGrid,
                    item.CollageTheme,
                    source.VideoStreamIndex,
                    item.Container,
                    HandleExportProgress,
                    ct);

                var outputs = result.RootElement.GetProperty("outputs");
                if (outputs.GetArrayLength() > 0)
                {
                    var first = outputs[0];
                    if (first.TryGetProperty("output", out var outEl))
                        item.OutputPath = outEl.GetString() ?? item.OutputPath;
                    if (first.TryGetProperty("decoded_frames", out var df) && df.TryGetInt32(out var frames))
                        item.DecodedFrames = frames;
                    if (first.TryGetProperty("max_video_timestamp_error_seconds", out var errEl) && errEl.TryGetDouble(out var errSec))
                        item.MaxTimestampErrorSeconds = errSec;
                    if (first.TryGetProperty("collage", out var colEl))
                        item.CollagePath = colEl.GetString();
                    if (first.TryGetProperty("source_ends_during_clip", out var eofEl))
                        item.SourceEndsDuringClip = eofEl.GetBoolean();
                }
            }

            item.Status = ExportTaskStatus.Completed;
            item.ProgressPercent = 100;
            item.EtaText = "";
        }
        catch (OperationCanceledException)
        {
            item.Status = ExportTaskStatus.Cancelled;
            item.ErrorMessage = "Cancelled by user.";
        }
        catch (Exception ex)
        {
            item.Status = ExportTaskStatus.Failed;
            item.ErrorMessage = ex.Message;
        }
        finally
        {
            sw.Stop();
            item.ElapsedSeconds = Math.Round(sw.Elapsed.TotalSeconds, 2);
            ItemUpdated?.Invoke(item);
        }
    }
}
