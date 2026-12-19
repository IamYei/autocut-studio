using AutoCut.Core.Models;
using AutoCut.Core.Services;
using Xunit;

namespace AutoCut.Tests;

public sealed class TimelineOperationsTests
{
    [Fact]
    public void SplitMergeMoveBoundaryMaintainContinuousCoverage()
    {
        const int totalFrames = 1000;
        const double duration = 33.333;
        var initial = TimelineOperations.CreateManualTimeline(totalFrames, duration);
        Assert.True(TimelineOperations.ValidateContinuous(initial, totalFrames).IsValid);

        var split = TimelineOperations.SplitAtFrame(initial, 400, totalFrames, duration, "stage");
        Assert.Equal(2, split.Count);
        Assert.Equal(400, split[0].EndFrame);
        Assert.Equal(400, split[1].StartFrame);
        Assert.True(TimelineOperations.ValidateContinuous(split, totalFrames).IsValid);

        var withChapter = TimelineOperations.AddChapter(split, split[1].Id, 450, 800, "song", "Song 1", totalFrames, duration);
        Assert.Single(withChapter[1].Chapters);
        Assert.True(TimelineOperations.ValidateContinuous(withChapter, totalFrames).IsValid);

        var moved = TimelineOperations.MoveSharedBoundary(withChapter, withChapter[0].Id, 500, totalFrames, duration);
        Assert.Equal(500, moved[0].EndFrame);
        Assert.Equal(500, moved[1].StartFrame);
        Assert.Equal(500, moved[1].Chapters[0].StartFrame);
        Assert.True(TimelineOperations.ValidateContinuous(moved, totalFrames).IsValid);

        var merged = TimelineOperations.MergeWithNext(moved, moved[0].Id);
        Assert.Single(merged);
        Assert.Equal(totalFrames, merged[0].EndFrame);
        Assert.Single(merged[0].Chapters);
        Assert.True(TimelineOperations.ValidateContinuous(merged, totalFrames).IsValid);
    }

    [Fact]
    public void SelectAllStagesExcludesTruncatedEncoreWhenRequested()
    {
        var segments = new List<SegmentItem>
        {
            new() { Id = "stage-01", Kind = "stage", StartFrame = 0, EndFrame = 500 },
            new() { Id = "mc-01", Kind = "mc", StartFrame = 500, EndFrame = 600 },
            new() { Id = "encore-01", Kind = "encore", StartFrame = 600, EndFrame = 900, SourceEndsDuringClip = true },
            new() { Id = "encore-02", Kind = "encore", StartFrame = 900, EndFrame = 1000, SourceEndsDuringClip = false }
        };

        var filtered = TimelineOperations.SelectAllStagesIds(segments, includeCompleteEncore: true, excludeTruncatedEncore: true);
        Assert.Contains("stage-01", filtered);
        Assert.DoesNotContain("encore-01", filtered);
        Assert.Contains("encore-02", filtered);
        Assert.DoesNotContain("mc-01", filtered);
    }

    [Fact]
    public void UndoRedoStackRestoresSnapshotsCleanly()
    {
        var undo = new UndoRedoManager<List<SegmentItem>>(l => l.Select(x => x.DeepClone()).ToList());
        var v1 = TimelineOperations.CreateManualTimeline(500, 10.0);
        undo.Record(v1);
        var v2 = TimelineOperations.SplitAtFrame(v1, 250, 500, 10.0);
        Assert.True(undo.CanUndo);

        var restored = undo.Undo(v2);
        Assert.NotNull(restored);
        Assert.Single(restored!);
        Assert.True(undo.CanRedo);

        var redone = undo.Redo(restored!);
        Assert.NotNull(redone);
        Assert.Equal(2, redone!.Count);
    }

    [Fact]
    public void CarveSegmentAtFramePreservesContinuousTimelineAtAllPositions()
    {
        const int totalFrames = 1200;
        const double duration = 40.0;
        var baseSegs = TimelineOperations.CreateManualTimeline(totalFrames, duration);

        // Carve at frame 0 (head)
        var (atStart, idStart) = TimelineOperations.CarveSegmentAtFrame(baseSegs, 0, 150, totalFrames, duration, "stage");
        Assert.True(TimelineOperations.ValidateContinuous(atStart, totalFrames).IsValid);
        Assert.Equal(2, atStart.Count);
        Assert.Equal(idStart, atStart[0].Id);
        Assert.Equal("stage", atStart[0].Kind);
        Assert.Equal(150, atStart[0].EndFrame);

        // Carve in middle
        var (atMid, idMid) = TimelineOperations.CarveSegmentAtFrame(atStart, 400, 200, totalFrames, duration, "mc");
        Assert.True(TimelineOperations.ValidateContinuous(atMid, totalFrames).IsValid);
        Assert.Equal(4, atMid.Count);
        Assert.Contains(atMid, s => s.Id == idMid && s.Kind == "mc" && s.StartFrame == 400 && s.EndFrame == 600);

        // Carve near tail clamping to end of range
        var (atTail, idTail) = TimelineOperations.CarveSegmentAtFrame(atMid, 1100, 300, totalFrames, duration, "encore");
        Assert.True(TimelineOperations.ValidateContinuous(atTail, totalFrames).IsValid);
        Assert.Contains(atTail, s => s.Id == idTail && s.Kind == "encore" && s.StartFrame == 1100 && s.EndFrame == totalFrames);
    }

    [Fact]
    public void SetInOutWorksOnFirstLastAndSingleSegmentAndDissolvePreservesCoverage()
    {
        const int totalFrames = 1000;
        const double duration = 40.0;
        var single = TimelineOperations.CreateManualTimeline(totalFrames, duration);
        var mainId = single[0].Id;

        // Setting In on the first/single segment carves an unclassified lead-in
        var afterIn = TimelineOperations.SetSegmentInPoint(single, mainId, 120, totalFrames, duration);
        Assert.Equal(2, afterIn.Count);
        Assert.Equal("unclassified", afterIn[0].Kind);
        Assert.Equal(0, afterIn[0].StartFrame);
        Assert.Equal(120, afterIn[0].EndFrame);
        Assert.Equal(mainId, afterIn[1].Id);
        Assert.Equal(120, afterIn[1].StartFrame);
        Assert.True(TimelineOperations.ValidateContinuous(afterIn, totalFrames).IsValid);

        // Setting Out on the last segment carves an unclassified tail
        var afterOut = TimelineOperations.SetSegmentOutPoint(afterIn, mainId, 820, totalFrames, duration);
        Assert.Equal(3, afterOut.Count);
        Assert.Equal(120, afterOut[1].StartFrame);
        Assert.Equal(820, afterOut[1].EndFrame);
        Assert.Equal(820, afterOut[2].StartFrame);
        Assert.Equal(totalFrames, afterOut[2].EndFrame);
        Assert.True(TimelineOperations.ValidateContinuous(afterOut, totalFrames).IsValid);

        // MergeWithPrevious keeps real segment metadata over unclassified head
        afterOut[1].Kind = "stage";
        afterOut[1].Artist = "aespa";
        var mergedPrev = TimelineOperations.MergeWithPrevious(afterOut, mainId);
        Assert.Equal(2, mergedPrev.Count);
        Assert.Equal("stage", mergedPrev[0].Kind);
        Assert.Equal("aespa", mergedPrev[0].Artist);
        Assert.Equal(0, mergedPrev[0].StartFrame);
        Assert.True(TimelineOperations.ValidateContinuous(mergedPrev, totalFrames).IsValid);

        // Dissolve removes tail cleanly
        var (dissolved, remainingId) = TimelineOperations.DissolveSegment(mergedPrev, mergedPrev[1].Id);
        Assert.Single(dissolved);
        Assert.Equal(mainId, remainingId);
        Assert.Equal(totalFrames, dissolved[0].EndFrame);
        Assert.True(TimelineOperations.ValidateContinuous(dissolved, totalFrames).IsValid);
    }
}
