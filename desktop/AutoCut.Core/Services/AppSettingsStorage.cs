using System.Text.Json;
using System.Text.Json.Serialization;

namespace AutoCut.Core.Services;

public sealed class AppSettings
{
    [JsonPropertyName("isDarkTheme")]
    public bool IsDarkTheme { get; set; } = true;

    [JsonPropertyName("languageCode")]
    public string LanguageCode { get; set; } = "zh-CN";

    [JsonPropertyName("pythonExecutablePath")]
    public string PythonExecutablePath { get; set; } = "";

    [JsonPropertyName("pipMirrorUrl")]
    public string PipMirrorUrl { get; set; } = "";

    [JsonPropertyName("defaultOutputDirectory")]
    public string DefaultOutputDirectory { get; set; } = "";

    [JsonPropertyName("defaultProgramPreset")]
    public string DefaultProgramPreset { get; set; } = "auto";

    [JsonPropertyName("defaultContainer")]
    public string DefaultContainer { get; set; } = "auto";

    [JsonPropertyName("defaultVideoCodec")]
    public string DefaultVideoCodec { get; set; } = "";

    [JsonPropertyName("defaultAudioCodec")]
    public string DefaultAudioCodec { get; set; } = "copy";

    [JsonPropertyName("isMetadataDrawerOpen")]
    public bool IsMetadataDrawerOpen { get; set; } = true;

    [JsonPropertyName("leftRailWidth")]
    public double LeftRailWidth { get; set; } = 272;

    [JsonPropertyName("timelineHeight")]
    public double TimelineHeight { get; set; } = 148;

    [JsonPropertyName("recordXServerUrl")]
    public string RecordXServerUrl { get; set; } = "http://127.0.0.1:8765";
}

[JsonSourceGenerationOptions(
    WriteIndented = true,
    PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(AppSettings))]
public sealed partial class AppSettingsJsonContext : JsonSerializerContext;

public static class AppSettingsStorage
{
    public static string DefaultPath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
        "AutoCutStudio",
        "settings.json");

    public static void Save(AppSettings settings, string? filePath = null)
    {
        var target = string.IsNullOrWhiteSpace(filePath) ? DefaultPath : filePath;
        var dir = Path.GetDirectoryName(Path.GetFullPath(target));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        var temp = target + ".tmp";
        var json = JsonSerializer.Serialize(settings, AppSettingsJsonContext.Default.AppSettings);
        File.WriteAllText(temp, json, ProjectStorage.Utf8NoBom);
        File.Move(temp, target, overwrite: true);
    }

    public static AppSettings Load(string? filePath = null)
    {
        var target = string.IsNullOrWhiteSpace(filePath) ? DefaultPath : filePath;
        try
        {
            if (!File.Exists(target))
                return new AppSettings();
            var json = File.ReadAllText(target).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(json))
                return new AppSettings();
            return JsonSerializer.Deserialize(json, AppSettingsJsonContext.Default.AppSettings) ?? new AppSettings();
        }
        catch
        {
            return new AppSettings();
        }
    }
}
