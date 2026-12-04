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
    private CancellationTokenSource? _runCts;

    public ExportQueueService(SidecarClient sidecar)
    {
        _sidecar = sidecar;
    }

    public bool IsRunning => _runCts is { IsCancellationRequested: false };

    public event Action<ExportQueueItem>? ItemUpdated;
    public event Action? QueueChanged;

    public void CancelCurrentRun()
    {
        _runCts?.Cancel();
    }

    public async Task RunPendingAsync(
        ProjectDocument project,
        IReadOnlyList<ExportQueueItem> queue,
        Action persistProject)
    {
        if (IsRunning)
            return;

        _runCts = new CancellationTokenSource();
        var ct = _runCts.Token;

        try
        {
            foreach (var item in queue)
            {
                if (item.Status is not (ExportTaskStatus.Queued or ExportTaskStatus.Interrupted))
                    continue;
                if (ct.IsCancellationRequested)
                {
                    item.Status = ExportTaskStatus.Cancelled;
                    ItemUpdated?.Invoke(item);
                    break;
                }

                await ExecuteSingleItemAsync(project, item, ct);
                persistProject();
            }
        }
        finally
        {
            _runCts.Dispose();
            _runCts = null;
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

    private async Task ExecuteSingleItemAsync(ProjectDocument project, ExportQueueItem item, CancellationToken ct)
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
        ItemUpdated?.Invoke(item);

        var sw = Stopwatch.StartNew();
        try
        {
            var reviewedPath = await _sidecar.ReviewAndSaveAsync(
                source.FilePath, source.WorkspaceDir, source.Segments, source.BroadcastPrefix, source.VideoStreamIndex, ct);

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
