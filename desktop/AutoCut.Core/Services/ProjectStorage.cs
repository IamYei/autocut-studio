using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using AutoCut.Core.Models;

namespace AutoCut.Core.Services;

[JsonSourceGenerationOptions(
    WriteIndented = true,
    PropertyNameCaseInsensitive = true,
    UseStringEnumConverter = true)]
[JsonSerializable(typeof(ProjectDocument))]
[JsonSerializable(typeof(List<SegmentItem>))]
[JsonSerializable(typeof(IReadOnlyList<SegmentItem>))]
[JsonSerializable(typeof(List<DetectionCandidate>))]
[JsonSerializable(typeof(List<FilmstripTile>))]
[JsonSerializable(typeof(List<ExportPlanJob>))]
[JsonSerializable(typeof(List<SetlistEntry>))]
[JsonSerializable(typeof(Dictionary<string, string>))]
public sealed partial class AutoCutJsonContext : JsonSerializerContext;

public static class ProjectStorage
{
    public static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public static string DefaultAutoSavePath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
        "AutoCutStudio",
        "autosave-session.autocutproj");

    public static bool HasAutoSaveSession => File.Exists(DefaultAutoSavePath);

    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        TypeInfoResolver = AutoCutJsonContext.Default
    };

    public static void Save(ProjectDocument project, string filePath)
    {
        project.UpdatedAtUtc = DateTime.UtcNow;
        var dir = Path.GetDirectoryName(Path.GetFullPath(filePath));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        if (File.Exists(filePath))
        {
            var backup = filePath + ".bak";
            File.Copy(filePath, backup, overwrite: true);
        }

        var temp = filePath + ".tmp";
        var json = JsonSerializer.Serialize(project, AutoCutJsonContext.Default.ProjectDocument);
        File.WriteAllText(temp, json, Utf8NoBom);
        File.Move(temp, filePath, overwrite: true);
    }

    public static ProjectDocument Load(string filePath)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Project file not found.", filePath);

        var json = File.ReadAllText(filePath);
        var doc = JsonSerializer.Deserialize(json, AutoCutJsonContext.Default.ProjectDocument)
                  ?? throw new InvalidDataException("Invalid .autocutproj document.");
        if (doc.SchemaVersion <= 0)
            doc.SchemaVersion = 1;
        return doc;
    }
}
