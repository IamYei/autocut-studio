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

public sealed record InferredSourceMetadata(
    string Date,
    string BroadcastPrefix,
    string EventName,
    string Episode,
    string ProgramPreset,
    string NamingPresetId,
    string Container);

public static partial class NamingEngine
{
    public static readonly string[] SupportedTokens =
    [
        "{date}", "{broadcast_prefix}", "{title}", "{artist}", "{label}",
        "{kind}", "{id}", "{res}", "{codec}", "{audio}", "{audio_suffix}",
        "{tag}", "{tag_suffix}", "{event}", "{award}", "{episode}"
    ];

    public static readonly string[] SupportedContainers = ["auto", "mkv", "mp4", "ts", "mov"];

    private static readonly Dictionary<string, string> CodecLabels = new(StringComparer.OrdinalIgnoreCase)
    {
        ["mpeg2-smart"] = "MPEG2",
        ["ffv1"] = "FFV1",
        ["h264"] = "H264",
        ["h264-hw"] = "H264",
        ["h264-nvenc"] = "H264",
        ["h264-qsv"] = "H264",
        ["h264-amf"] = "H264",
        ["hevc-videotoolbox"] = "HEVC",
        ["hevc-hw"] = "HEVC",
        ["hevc-nvenc"] = "HEVC",
        ["hevc-qsv"] = "HEVC",
        ["hevc-amf"] = "HEVC",
        ["hevc-smart"] = "HEVC",
        ["stream-copy"] = "COPY"
    };

    [GeneratedRegex(@"[<>:""/\\|?*\x00-\x1f\x7f]")]
    private static partial Regex InvalidCharsRegex();

    [GeneratedRegex(@"^(\d{6})(?=[ ._\-]|$)")]
    private static partial Regex LeadingDateRegex();

    [GeneratedRegex(@"(?:^|[ ._\-\[])(?:20)?(\d{2})[.\-_]?(\d{2})[.\-_]?(\d{2})(?=[ ._\-\]]|$)")]
    private static partial Regex AnyDateRegex();

    [GeneratedRegex(@"(?:\(\s*(\d+)\s*회\s*\)|(\d+)\s*회\b|\b[Ee][Pp]\.?\s*(\d+)\b|\bE(\d{2,4})\b)")]
    private static partial Regex EpisodeRegex();

    [GeneratedRegex(@"^(\d{6}) (.+?)\s+(?:\(\s*\d+\s*회\s*\)|\d+\s*회\b)")]
    private static partial Regex BroadcastPrefixRegex();

    [GeneratedRegex(@"\b(?:2160p|1080[pi]|720p|4K|UHD|HDTV|WEB-DL|MPEG2|HEVC|H\.?264|H\.?265|AAC|AC3|FLAC)\b.*", RegexOptions.IgnoreCase)]
    private static partial Regex TechSuffixRegex();

    [GeneratedRegex(@"\{([a-zA-Z0-9_]+)\}")]
    private static partial Regex TokenRegex();

    public static InferredSourceMetadata InferSourceMetadata(string filePath)
    {
        var stem = Path.GetFileNameWithoutExtension(filePath) ?? "";
        var lower = stem.ToLowerInvariant();
        var rawExt = (Path.GetExtension(filePath) ?? "").TrimStart('.').ToLowerInvariant();
        if (rawExt == "m2ts") rawExt = "ts";
        var container = rawExt is "mkv" or "mp4" or "ts" or "mov" ? rawExt : "mkv";

        var date = "";
        var dm = AnyDateRegex().Match(stem);
        if (dm.Success)
        {
            var cand = dm.Groups[1].Value + dm.Groups[2].Value + dm.Groups[3].Value;
            if (DateTime.TryParseExact(cand, "yyMMdd", null, System.Globalization.DateTimeStyles.None, out _))
                date = cand;
        }

        var episode = "";
        var em = EpisodeRegex().Match(stem);
        if (em.Success)
        {
            for (var i = 1; i < em.Groups.Count; i++)
            {
                if (em.Groups[i].Success && !string.IsNullOrWhiteSpace(em.Groups[i].Value))
                {
                    episode = em.Groups[i].Value;
                    break;
                }
            }
        }

        var prefix = "";
        var pm = BroadcastPrefixRegex().Match(stem);
        if (pm.Success)
        {
            prefix = $"{pm.Groups[1].Value} {pm.Groups[2].Value}".Trim();
        }
        else if (!string.IsNullOrEmpty(date))
        {
            prefix = TechSuffixRegex().Replace(stem, "").Trim(' ', '.', '_', '-');
        }

        var eventName = prefix;
        if (!string.IsNullOrEmpty(date) && eventName.StartsWith(date, StringComparison.Ordinal))
            eventName = eventName[date.Length..].Trim(' ', '.', '_', '-');
        if (string.IsNullOrWhiteSpace(eventName))
            eventName = TechSuffixRegex().Replace(stem, "").Trim(' ', '.', '_', '-');
        if (string.IsNullOrWhiteSpace(eventName))
            eventName = stem;

        var preset =
            lower.Contains("인기가요") || lower.Contains("inkigayo") ? "inkigayo" :
            lower.Contains("뮤직뱅크") || lower.Contains("music bank") || lower.Contains("musicbank") || lower.Contains("music-bank") ? "music-bank" :
            lower.Contains("mama") || lower.Contains("mma") || lower.Contains("gda") || lower.Contains("awards") || lower.Contains("시상식") ? "award-show" :
            lower.Contains("가요대전") || lower.Contains("가요대축제") || lower.Contains("가요대제전") || lower.Contains("gayo") ? "gayo-festival" :
            lower.Contains("kcon") || lower.Contains("concert") || lower.Contains("festival") || lower.Contains("콘서트") ? "concert-festival" :
            lower.Contains("엠카운트다운") || lower.Contains("m countdown") || lower.Contains("음악중심") || lower.Contains("music core") || lower.Contains("쇼챔피언") ? "weekly-music" :
            "auto";

        var namingId =
            lower.Contains("mnet plus") && lower.Contains("web-dl") ? "mnet-plus" :
            preset == "award-show" ? "award" :
            !string.IsNullOrEmpty(prefix) ? "broadcast" :
            "clean";

        return new InferredSourceMetadata(date, prefix, eventName, episode, preset, namingId, container);
    }

    public static string ResolveContainerExtension(string? sourcePath, string containerSetting, string codec)
    {
        var norm = (containerSetting ?? "auto").Trim().TrimStart('.').ToLowerInvariant();
        if (norm == "m2ts") norm = "ts";
        if (norm == "auto" || string.IsNullOrEmpty(norm))
        {
            var srcExt = string.IsNullOrWhiteSpace(sourcePath)
                ? ""
                : (Path.GetExtension(sourcePath) ?? "").TrimStart('.').ToLowerInvariant();
            if (srcExt == "m2ts") srcExt = "ts";
            norm = srcExt is "mkv" or "mp4" or "ts" or "mov" ? srcExt : "mkv";
        }
        if (codec is "ffv1" or "mpeg2-smart" or "hevc-smart")
            return "mkv";
        return norm is "mkv" or "mp4" or "ts" or "mov" ? norm : "mkv";
    }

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
        string? eventName = null,
        string containerSetting = "auto")
    {
        var ext = "." + ResolveContainerExtension(source.FilePath, containerSetting, codec);
        var label = segment.NamingLabel;
        var artist = segment.Artist?.Trim() ?? "";
        var content = segment.DisplayTitle;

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
        string audio;
        if (string.IsNullOrWhiteSpace(audioCodec) || source.NoAudio)
        {
            audio = "";
        }
        else if (audioCodec.Equals("copy", StringComparison.OrdinalIgnoreCase))
        {
            var primary = source.AudioStreams.FirstOrDefault(a => a.Enabled) ?? source.AudioStreams.FirstOrDefault();
            audio = !string.IsNullOrWhiteSpace(primary?.CodecName) ? primary.CodecName.ToUpperInvariant() : "COPY";
        }
        else
        {
            audio = audioCodec.ToUpperInvariant();
        }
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
        foreach (var known in new[] { ".mkv", ".mp4", ".ts", ".mov" })
        {
            if (sanitized.EndsWith(known, StringComparison.OrdinalIgnoreCase))
            {
                sanitized = sanitized[..^known.Length];
                break;
            }
        }
        if (string.IsNullOrWhiteSpace(sanitized))
        {
            sanitized = segment.Id;
            error ??= "Template produced an empty filename.";
        }
        if (Encoding.UTF8.GetByteCount(sanitized) > 240)
        {
            error ??= "Filename exceeds 240 UTF-8 bytes.";
        }
        return ($"{sanitized}{ext}", error);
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
        string? eventName = null,
        string containerSetting = "auto")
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
            var (name, err) = Render(source, seg, codec, audioCodec, template, dateOverride, releaseTag, eventName, containerSetting);
            var conflict = !seen.Add(name) || existing.Contains(name);
            if (conflict && err is null)
                err = existing.Contains(name) ? "File already exists in output directory" : "Duplicate filename in batch";
            items.Add(new FilenamePreviewItem(seg.Id, name, conflict, err));
        }
        return items;
    }
}
