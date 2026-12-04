using AutoCut.Core.Models;
using AutoCut.Media.Queue;
using AutoCut.Media.Sidecar;
using Xunit;

namespace AutoCut.Tests;

public sealed class ExportQueueSafetyTests
{
    [Fact]
    public void CancelCurrentRunIsSafeWhenIdleRepeatedOrConcurrent()
    {
        var sidecar = new SidecarClient();
        var service = new ExportQueueService(sidecar);

        // Idle cancel should be a no-op
        service.CancelCurrentRun();
        service.CancelCurrentRun();
        Assert.False(service.IsRunning);

        // Concurrent repeated cancels while no run is active never throw
        Parallel.For(0, 16, _ => service.CancelCurrentRun());
    }

    [Fact]
    public async Task CancellingQueuedRunMarksItemsCancelledWithoutDisposingRace()
    {
        var sidecar = new SidecarClient(new SidecarOptions { PythonExecutable = "nonexistent-python-for-test" });
        var service = new ExportQueueService(sidecar);
        var notified = new List<string>();

        var item1 = new ExportQueueItem { DisplayName = "Stage 01", Status = ExportTaskStatus.Queued, OutputPath = "/tmp/out1.mkv" };
        var item2 = new ExportQueueItem { DisplayName = "Stage 02", Status = ExportTaskStatus.Queued, OutputPath = "/tmp/out2.mkv" };
        item1.PropertyChanged += (_, _) => notified.Add("item1");
        item2.PropertyChanged += (_, _) => notified.Add("item2");

        item1.NotifyUpdated();
        item2.NotifyUpdated();
        Assert.Equal(2, notified.Count);

        service.ItemUpdated += item =>
        {
            item.NotifyUpdated();
        };

        var project = new ProjectDocument();
        await service.RunPendingAsync(project, [item1, item2], () =>
        {
            // Trigger cancel mid-queue right after item1 completes/fails
            service.CancelCurrentRun();
            service.CancelCurrentRun();
        });

        Assert.False(service.IsRunning);
        Assert.Equal(ExportTaskStatus.Cancelled, item2.Status);
        // Repeated post-finish cancels must never throw ObjectDisposedException
        service.CancelCurrentRun();
    }
}
