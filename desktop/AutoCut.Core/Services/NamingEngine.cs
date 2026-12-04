using System.Text;
using System.Text.RegularExpressions;
using AutoCut.Core.Edition;
using AutoCut.Core.Models;

namespace AutoCut.Core.Services;

public sealed record NamingPreset(
    string Id,
    string Name,
    string Template,
    bool IsInternalOnly = false);

public sealed record FilenamePreviewItem(
    string ClipId,
    string RenderedName,
    bool HasConflict,
    string? Error);

public static partial class NamingEngine
{
    public static readonly string[] SupportedTokens =
    [
        "{date}", "{broadcast_prefix}", "{title}", "{artist}", "{label}",
        "{kind}", "{id}", "{res}", "{codec}", "{audio}", "{audio_suffix}",
        "{tag}", "{tag_suffix}", "{event}", "{award}", "{episode}"
    ];

    private static readonly Dictionary<string, string> CodecLabels = new(StringComparer.OrdinalIgnoreCase)
    {
        ["mpeg2-smart"] = "MPEG2",
        ["ffv1"] = "FFV1",
        ["h264"] = "H264",
        ["hevc-videotoolbox"] = "HEVC",
        ["hevc-smart"] = "HEVC",
        ["stream-copy"] = "COPY"
    };

    [GeneratedRegex(@"[<>:""/\\|?*\x00-\x1f\x7f]")]
    private static partial Regex InvalidCharsRegex();

    [GeneratedRegex(@"^(\d{6})(?=[ ._\-]|$)")]
    private static partial Regex LeadingDateRegex();

    [GeneratedRegex(@"\{([a-zA-Z0-9_]+)\}")]
    private static partial Regex TokenRegex();

    public static IReadOnlyList<NamingPreset> GetPresets(EditionProfile edition)
    {
        var list = new List<NamingPreset>
        {
            new("broadcast", "Broadcast Standard", "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}"),
            new("mnet-plus", "Mnet Plus WEB-DL", "{date}.Mnet Plus.{title}.WEB-DL.{res}.{codec}{tag_suffix}"),
            new("award", "Award Ceremony", "{date} {event} {title} {res}.{codec}{audio_suffix}{tag_suffix}"),
            new("clean", "Clean Archival", "{date} {title} [{kind}] {res}.{codec}"),
        };

        if (edition.EnableInternalNamingPresets)
        {
            list.Add(new NamingPreset(
                "internal-team",
                "Internal Studio Release",
                "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}-buguibgi",
                IsInternalOnly: true));
        }

        return list;
    }

    public static (string Filename, string? Error) Render(
        EventSource source,
        SegmentItem segment,
        string codec,
        string? audioCodec,
        string template,
        string? dateOverride = null,
        string? releaseTag = null,
        string? eventName = null)
    {
        var label = !string.IsNullOrWhiteSpace(segment.FilenameLabel) ? segment.FilenameLabel!
            : !string.IsNullOrWhiteSpace(segment.Title) ? segment.Title!
            : segment.Id;
        var artist = segment.Artist?.Trim() ?? "";
        var content = !string.IsNullOrWhiteSpace(artist) ? $"{artist} - {label}" : label;

        var prefix = source.BroadcastPrefix?.Trim() ?? "";
        var date = dateOverride?.Trim();
        if (string.IsNullOrEmpty(date))
        {
            var probe = !string.IsNullOrEmpty(prefix) ? prefix : Path.GetFileNameWithoutExtension(source.FilePath);
            var m = LeadingDateRegex().Match(probe);
            date = m.Success ? m.Groups[1].Value : DateTime.Now.ToString("yyMMdd");
        }

        var res = string.IsNullOrWhiteSpace(source.ResolutionLabel)
            ? (source.IsInterlaced ? "1080i" : "1080p")
            : source.ResolutionLabel;
        var codecLabel = CodecLabels.TryGetValue(codec, out var mapped) ? mapped : codec.ToUpperInvariant();
        var audio = string.IsNullOrWhiteSpace(audioCodec) || source.NoAudio ? "" : audioCodec.ToUpperInvariant();
        var tag = releaseTag?.Trim() ?? "";

        var fields = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["date"] = date,
            ["broadcast_prefix"] = prefix,
            ["title"] = content,
            ["label"] = label,
            ["artist"] = artist,
            ["kind"] = segment.Kind,
            ["id"] = segment.Id,
            ["res"] = res,
            ["codec"] = codecLabel,
            ["audio"] = audio,
            ["audio_suffix"] = string.IsNullOrEmpty(audio) ? "" : $".{audio}",
            ["tag"] = tag,
            ["tag_suffix"] = string.IsNullOrEmpty(tag) ? "" : $"-{tag}",
            ["event"] = !string.IsNullOrWhiteSpace(segment.Event) ? segment.Event! : (eventName ?? ""),
            ["award"] = segment.Award ?? "",
            ["episode"] = segment.Episode ?? "",
        };

        string? error = null;
        var effectiveTemplate = string.IsNullOrWhiteSpace(template)
            ? (string.IsNullOrEmpty(prefix)
                ? "{title} {res}.{codec}{audio_suffix}{tag_suffix}"
                : "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}")
            : template;

        var replaced = TokenRegex().Replace(effectiveTemplate, match =>
        {
            var key = match.Groups[1].Value;
            if (!fields.TryGetValue(key, out var val))
            {
                error ??= $"Unsupported token: {{{key}}}";
                return "";
            }
            if (string.IsNullOrEmpty(val) && key is "date" or "broadcast_prefix")
            {
                error ??= $"Missing required value for {{{key}}}";
            }
            return val;
        });

        var collapsed = string.Join(" ", replaced.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        var sanitized = InvalidCharsRegex().Replace(collapsed, "_").Trim(' ', '.');
        if (sanitized.EndsWith(".mkv", StringComparison.OrdinalIgnoreCase))
            sanitized = sanitized[..^4];
        if (string.IsNullOrWhiteSpace(sanitized))
        {
            sanitized = segment.Id;
            error ??= "Template produced an empty filename.";
        }
        if (Encoding.UTF8.GetByteCount(sanitized) > 240)
        {
            error ??= "Filename exceeds 240 UTF-8 bytes.";
        }
        return ($"{sanitized}.mkv", error);
    }

    public static List<FilenamePreviewItem> PreviewBatch(
        EventSource source,
        IEnumerable<SegmentItem> segments,
        string codec,
        string? audioCodec,
        string template,
        string? outputDirectory,
        string? dateOverride = null,
        string? releaseTag = null,
        string? eventName = null)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var existing = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(outputDirectory) && Directory.Exists(outputDirectory))
        {
            foreach (var file in Directory.EnumerateFiles(outputDirectory))
                existing.Add(Path.GetFileName(file));
        }

        var items = new List<FilenamePreviewItem>();
        foreach (var seg in segments)
        {
            var (name, err) = Render(source, seg, codec, audioCodec, template, dateOverride, releaseTag, eventName);
            var conflict = !seen.Add(name) || existing.Contains(name);
            if (conflict && err is null)
                err = existing.Contains(name) ? "File already exists in output directory" : "Duplicate filename in batch";
            items.Add(new FilenamePreviewItem(seg.Id, name, conflict, err));
        }
        return items;
    }
}
