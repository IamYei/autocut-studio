using AutoCut.Core.Models;

namespace AutoCut.Core.Services;

/// <summary>
/// Enforces AutoCut's strict continuous timeline invariants:
/// zero-based integer source frames [start_frame, end_frame),
/// no gaps or overlaps across 0..frameCount, chapters bounded within parent.
/// </summary>
public static class TimelineOperations
{
    public static double FrameToSeconds(int frame, int frameCount, double durationSeconds)
    {
        if (frameCount <= 0 || durationSeconds <= 0)
            return 0;
        return Math.Round((double)Math.Clamp(frame, 0, frameCount) / frameCount * durationSeconds, 6);
    }

    public static List<SegmentItem> CreateManualTimeline(int frameCount, double durationSeconds)
    {
        if (frameCount <= 0)
            return new List<SegmentItem>();
        return new List<SegmentItem>
        {
            new()
            {
                Id = "unclassified-0",
                Kind = "unclassified",
                State = "needs_review",
                StartFrame = 0,
                EndFrame = frameCount,
                StartSeconds = 0,
                EndSeconds = durationSeconds
            }
        };
    }

    public static string GenerateUniqueId(IEnumerable<SegmentItem> segments, string prefix)
    {
        var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var seg in segments)
        {
            used.Add(seg.Id);
            foreach (var ch in seg.Chapters)
                used.Add(ch.Id);
        }

        for (var i = 1; i < 10000; i++)
        {
            var candidate = $"{prefix}-{i:D2}";
            if (!used.Contains(candidate))
                return candidate;
        }
        return $"{prefix}-{Guid.NewGuid().ToString("N")[..6]}";
    }

    public static List<SegmentItem> SplitAtFrame(
        IReadOnlyList<SegmentItem> segments,
        int splitFrame,
        int frameCount,
        double durationSeconds,
        string? newRightKind = null)
    {
        var copy = segments.Select(s => s.DeepClone()).OrderBy(s => s.StartFrame).ToList();
        var idx = copy.FindIndex(s => splitFrame > s.StartFrame && splitFrame < s.EndFrame);
        if (idx < 0)
            return copy;

        var target = copy[idx];
        var rightId = GenerateUniqueId(copy, newRightKind ?? target.Kind);
        var right = new SegmentItem
        {
            Id = rightId,
            Kind = newRightKind ?? target.Kind,
            State = "needs_review",
            StartFrame = splitFrame,
            EndFrame = target.EndFrame,
            StartSeconds = FrameToSeconds(splitFrame, frameCount, durationSeconds),
            EndSeconds = target.EndSeconds
        };

        // Partition chapters cleanly across the split point
        var leftChapters = new List<ChapterItem>();
        var rightChapters = new List<ChapterItem>();
        foreach (var ch in target.Chapters)
        {
            if (ch.EndFrame <= splitFrame)
            {
                leftChapters.Add(ch);
            }
            else if (ch.StartFrame >= splitFrame)
            {
                ch.ParentId = right.Id;
                rightChapters.Add(ch);
            }
            else
            {
                // Clip crossing chapter to left side
                ch.EndFrame = splitFrame;
                ch.EndSeconds = right.StartSeconds;
                if (ch.EndFrame > ch.StartFrame)
                    leftChapters.Add(ch);
            }
        }

        target.EndFrame = splitFrame;
        target.EndSeconds = right.StartSeconds;
        target.Chapters = leftChapters;
        right.Chapters = rightChapters;

        copy.Insert(idx + 1, right);
        return copy;
    }

    public static List<SegmentItem> MergeWithNext(
        IReadOnlyList<SegmentItem> segments,
        string segmentId)
    {
        var copy = segments.Select(s => s.DeepClone()).OrderBy(s => s.StartFrame).ToList();
        var idx = copy.FindIndex(s => s.Id == segmentId);
        if (idx < 0 || idx + 1 >= copy.Count)
            return copy;

        var left = copy[idx];
        var right = copy[idx + 1];
        left.EndFrame = right.EndFrame;
        left.EndSeconds = right.EndSeconds;
        left.SourceEndsDuringClip = left.SourceEndsDuringClip || right.SourceEndsDuringClip;

        foreach (var ch in right.Chapters)
        {
            ch.ParentId = left.Id;
            left.Chapters.Add(ch);
        }
        left.Chapters.Sort((a, b) => a.StartFrame.CompareTo(b.StartFrame));

        copy.RemoveAt(idx + 1);
        return copy;
    }

    /// <summary>
    /// Moves a shared boundary between two adjacent segments while keeping chapters inside bounds.
    /// </summary>
    public static List<SegmentItem> MoveSharedBoundary(
        IReadOnlyList<SegmentItem> segments,
        string leftSegmentId,
        int newBoundaryFrame,
        int frameCount,
        double durationSeconds)
    {
        var copy = segments.Select(s => s.DeepClone()).OrderBy(s => s.StartFrame).ToList();
        var idx = copy.FindIndex(s => s.Id == leftSegmentId);
        if (idx < 0 || idx + 1 >= copy.Count)
            return copy;

        var left = copy[idx];
        var right = copy[idx + 1];
        var clamped = Math.Clamp(newBoundaryFrame, left.StartFrame + 1, right.EndFrame - 1);
        var sec = FrameToSeconds(clamped, frameCount, durationSeconds);

        left.EndFrame = clamped;
        left.EndSeconds = sec;
        right.StartFrame = clamped;
        right.StartSeconds = sec;

        ClampChapters(left, frameCount, durationSeconds);
        ClampChapters(right, frameCount, durationSeconds);
        return copy;
    }

    public static List<SegmentItem> SetSegmentInPoint(
        IReadOnlyList<SegmentItem> segments,
        string segmentId,
        int frame,
        int frameCount,
        double durationSeconds)
    {
        var copy = segments.Select(s => s.DeepClone()).OrderBy(s => s.StartFrame).ToList();
        var idx = copy.FindIndex(s => s.Id == segmentId);
        if (idx <= 0)
            return copy;
        return MoveSharedBoundary(copy, copy[idx - 1].Id, frame, frameCount, durationSeconds);
    }

    public static List<SegmentItem> SetSegmentOutPoint(
        IReadOnlyList<SegmentItem> segments,
        string segmentId,
        int frame,
        int frameCount,
        double durationSeconds)
    {
        var copy = segments.Select(s => s.DeepClone()).OrderBy(s => s.StartFrame).ToList();
        var idx = copy.FindIndex(s => s.Id == segmentId);
        if (idx < 0 || idx + 1 >= copy.Count)
            return copy;
        return MoveSharedBoundary(copy, segmentId, frame, frameCount, durationSeconds);
    }

    public static List<SegmentItem> AddChapter(
        IReadOnlyList<SegmentItem> segments,
        string parentSegmentId,
        int startFrame,
        int endFrame,
        string kind,
        string title,
        int frameCount,
        double durationSeconds)
    {
        var copy = segments.Select(s => s.DeepClone()).ToList();
        var parent = copy.FirstOrDefault(s => s.Id == parentSegmentId);
        if (parent is null)
            return copy;

        var s = Math.Clamp(startFrame, parent.StartFrame, parent.EndFrame - 1);
        var e = Math.Clamp(endFrame, s + 1, parent.EndFrame);
        var chapterId = GenerateUniqueId(copy, string.IsNullOrWhiteSpace(kind) ? "ch" : kind);
        parent.Chapters.Add(new ChapterItem
        {
            Id = chapterId,
            ParentId = parent.Id,
            Kind = string.IsNullOrWhiteSpace(kind) ? "song" : kind,
            Title = string.IsNullOrWhiteSpace(title) ? chapterId : title,
            StartFrame = s,
            EndFrame = e,
            StartSeconds = FrameToSeconds(s, frameCount, durationSeconds),
            EndSeconds = FrameToSeconds(e, frameCount, durationSeconds)
        });
        parent.Chapters.Sort((a, b) => a.StartFrame.CompareTo(b.StartFrame));
        return copy;
    }

    /// <summary>
    /// PRD & UI_HANDOFF rule: "All Stages" includes complete stages and complete encores,
    /// while optionally excluding encores truncated by source EOF (source_ends_during_clip).
    /// </summary>
    public static List<string> SelectAllStagesIds(
        IEnumerable<SegmentItem> segments,
        bool includeCompleteEncore = true,
        bool excludeTruncatedEncore = true)
    {
        var ids = new List<string>();
        foreach (var seg in segments)
        {
            if (seg.Kind.Equals("stage", StringComparison.OrdinalIgnoreCase))
            {
                ids.Add(seg.Id);
            }
            else if (includeCompleteEncore
                     && seg.Kind.Equals("encore", StringComparison.OrdinalIgnoreCase)
                     && (!excludeTruncatedEncore || !seg.SourceEndsDuringClip))
            {
                ids.Add(seg.Id);
            }
        }
        return ids;
    }

    public static (bool IsValid, string? Error) ValidateContinuous(IReadOnlyList<SegmentItem> segments, int frameCount)
    {
        if (frameCount <= 0)
            return (false, "Frame count must be positive.");
        if (segments.Count == 0)
            return (false, "Timeline has no segments.");

        var cursor = 0;
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var seg in segments)
        {
            if (string.IsNullOrWhiteSpace(seg.Id) || !seen.Add(seg.Id))
                return (false, $"Duplicate or empty segment ID: {seg.Id}");
            if (seg.StartFrame != cursor || seg.EndFrame <= seg.StartFrame)
                return (false, $"Non-continuous range on {seg.Id}: expected start {cursor}, got [{seg.StartFrame}, {seg.EndFrame}).");
            foreach (var ch in seg.Chapters)
            {
                if (string.IsNullOrWhiteSpace(ch.Id) || !seen.Add(ch.Id))
                    return (false, $"Duplicate or empty chapter ID: {ch.Id}");
                if (ch.StartFrame < seg.StartFrame || ch.EndFrame > seg.EndFrame || ch.EndFrame <= ch.StartFrame)
                    return (false, $"Chapter {ch.Id} lies outside parent {seg.Id}.");
            }
            cursor = seg.EndFrame;
        }
        return cursor == frameCount
            ? (true, null)
            : (false, $"Timeline ends at frame {cursor}, expected {frameCount}.");
    }

    private static void ClampChapters(SegmentItem segment, int frameCount, double durationSeconds)
    {
        var kept = new List<ChapterItem>();
        foreach (var ch in segment.Chapters)
        {
            var s = Math.Max(ch.StartFrame, segment.StartFrame);
            var e = Math.Min(ch.EndFrame, segment.EndFrame);
            if (e > s)
            {
                ch.StartFrame = s;
                ch.EndFrame = e;
                ch.StartSeconds = FrameToSeconds(s, frameCount, durationSeconds);
                ch.EndSeconds = FrameToSeconds(e, frameCount, durationSeconds);
                kept.Add(ch);
            }
        }
        segment.Chapters = kept;
    }
}
