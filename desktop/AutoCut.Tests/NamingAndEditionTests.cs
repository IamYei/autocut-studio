using AutoCut.Core.Edition;
using AutoCut.Core.Models;
using AutoCut.Core.Services;
using AutoCut.Media.Sidecar;
using Xunit;

namespace AutoCut.Tests;

public sealed class NamingAndEditionTests
{
    [Fact]
    public void ExternalAndInternalEditionsHaveDistinctCapabilitiesAndPresets()
    {
        var external = EditionProfile.Create(AppEdition.External);
        var internalEd = EditionProfile.Create(AppEdition.Internal);

        Assert.False(external.IsInternal);
        Assert.False(external.EnableModelTrainingTools);
        Assert.False(external.EnableRecordXBridge);
        Assert.Equal("", external.DefaultReleaseTag);

        Assert.True(internalEd.IsInternal);
        Assert.True(internalEd.EnableModelTrainingTools);
        Assert.True(internalEd.EnableRecordXBridge);
        Assert.Equal("buguibgi", internalEd.DefaultReleaseTag);

        var extPresets = NamingEngine.GetPresets(external);
        var intPresets = NamingEngine.GetPresets(internalEd);
        Assert.True(intPresets.Count > extPresets.Count);
        Assert.DoesNotContain(extPresets, p => p.IsInternalOnly);
        Assert.Contains(intPresets, p => p.IsInternalOnly);
    }

    [Fact]
    public void NamingEngineAutoMatchesSourceExtensionAndSupportsManualOverride()
    {
        var tsSrc = new EventSource
        {
            FilePath = "261120 KBS2 뮤직뱅크 1315회.ts",
            BroadcastPrefix = "261120 KBS2 뮤직뱅크",
            ResolutionLabel = "1080i",
            FieldOrder = "tt"
        };
        var mp4Src = new EventSource
        {
            FilePath = "260118 SBS 인기가요 1333회.mp4",
            BroadcastPrefix = "260118 SBS 인기가요",
            ResolutionLabel = "1080p",
            FieldOrder = "progressive"
        };
        var s1 = new SegmentItem { Id = "award-01", Kind = "award", Artist = "NCT DREAM", Title = "1위 수상 NCT DREAM" };
        var s2 = new SegmentItem { Id = "award-02", Kind = "award", Artist = "NCT DREAM", FilenameLabel = "1위 수상" };

        // Auto container matches .ts source extension under stream-copy
        var (tsName, tsErr) = NamingEngine.Render(
            tsSrc, s1, "stream-copy", "aac",
            "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}",
            releaseTag: "buguibgi",
            containerSetting: "auto");
        Assert.Null(tsErr);
        Assert.Equal("261120 KBS2 뮤직뱅크 NCT DREAM - 1위 수상 1080i.COPY.AAC-buguibgi.ts", tsName);

        // Auto container matches .mp4 source extension under stream-copy / h264
        var (mp4Name, mp4Err) = NamingEngine.Render(
            mp4Src, s1, "h264", "aac",
            "{broadcast_prefix} {title}",
            containerSetting: "auto");
        Assert.Null(mp4Err);
        Assert.EndsWith(".mp4", mp4Name);

        // Explicit .mkv override still works
        var (mkvName, mkvErr) = NamingEngine.Render(
            tsSrc, s1, "stream-copy", "aac",
            "{broadcast_prefix} {title}",
            containerSetting: "mkv");
        Assert.Null(mkvErr);
        Assert.EndsWith(".mkv", mkvName);

        // FFV1 and smart-render force mkv even if source is .mp4
        Assert.Equal("mkv", NamingEngine.ResolveContainerExtension("clip.mp4", "auto", "ffv1"));
        Assert.Equal("mkv", NamingEngine.ResolveContainerExtension("clip.mp4", "auto", "hevc-smart"));
        Assert.Equal("mp4", NamingEngine.ResolveContainerExtension("clip.mp4", "auto", "stream-copy"));
        Assert.Equal("mp4", NamingEngine.ResolveContainerExtension("clip.mp4", "auto", "hevc-nvenc"));
        Assert.Equal("mp4", NamingEngine.ResolveContainerExtension("clip.mp4", "auto", "h264-nvenc"));

        foreach (var (codecId, expectedLabel) in new[]
                 {
                     ("hevc-nvenc", "HEVC"),
                     ("h264-nvenc", "H264"),
                     ("hevc-hw", "HEVC"),
                     ("hevc-qsv", "HEVC"),
                     ("hevc-amf", "HEVC")
                 })
        {
            var (gpuName, gpuErr) = NamingEngine.Render(
                mp4Src, s1, codecId, "aac",
                "{broadcast_prefix} {title}.{codec}",
                containerSetting: "auto");
            Assert.Null(gpuErr);
            Assert.Contains($".{expectedLabel}.", gpuName, StringComparison.Ordinal);
        }

        var batch = NamingEngine.PreviewBatch(
            tsSrc, [s1, s2], "mpeg2-smart", "aac",
            "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}",
            outputDirectory: null, releaseTag: "buguibgi", containerSetting: "auto");
        Assert.False(batch[0].HasConflict);
        Assert.True(batch[1].HasConflict);
    }

    [Fact]
    public void InferSourceMetadataParsesBroadcastDateShowAndPreset()
    {
        var mb = NamingEngine.InferSourceMetadata("/media/2026-01-16 KBS2 뮤직뱅크 E1315 1080i.ts");
        Assert.Equal("260116", mb.Date);
        Assert.Equal("music-bank", mb.ProgramPreset);
        Assert.Contains("뮤직뱅크", mb.EventName);
        Assert.Equal("ts", mb.Container);

        var mama = NamingEngine.InferSourceMetadata("261128 2026 MAMA Awards Day 1.mp4");
        Assert.Equal("261128", mama.Date);
        Assert.Equal("award-show", mama.ProgramPreset);
        Assert.Equal("mp4", mama.Container);
    }

    [Fact]
    public void SidecarExtractReadableErrorFiltersWarningsAndSurfacesRootCause()
    {
        var noisyTrace =
            "/opt/miniconda3/lib/python3.13/site-packages/requests/__init__.py:113: RequestsDependencyWarning: urllib3 doesn't match!\n" +
            "  warnings.warn(\n" +
            "Traceback (most recent call last):\n" +
            "  File \"<frozen runpy>\", line 198, in _run_module_as_main\n" +
            "ModuleNotFoundError: No module named 'cv2'\n";

        var readable = SidecarClient.ExtractReadableError(noisyTrace, 1);
        Assert.Contains("ModuleNotFoundError: No module named 'cv2'", readable);
        Assert.DoesNotContain("Traceback", readable);
    }

    [Fact]
    public void ProjectStorageRoundTripsAtomicallyWithAllPrdMetadataFields()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"autocut-proj-{Guid.NewGuid():N}.autocutproj");
        try
        {
            var seg = new SegmentItem
            {
                Id = "stage-01",
                Kind = "stage",
                Artist = "aespa",
                ArtistAliases = "에스파",
                Title = "Supernova",
                StartNote = "Lights up",
                EndNote = "Ending fairy",
                KindVerified = true,
                BoundaryVerified = true,
                IdentityVerified = false,
                PadBeforeSeconds = 1.5,
                PadAfterSeconds = 2.0,
                CustomMetadata = new Dictionary<string, string> { ["NETWORK"] = "KBS2" }
            };
            var clone = seg.DeepClone();
            Assert.Equal("에스파", clone.ArtistAliases);
            Assert.Equal("Lights up", clone.StartNote);
            Assert.True(clone.KindVerified);
            Assert.Equal(1.5, clone.PadBeforeSeconds);
            Assert.Equal("KBS2", clone.CustomMetadata["NETWORK"]);

            var doc = new ProjectDocument
            {
                EventName = "2026 MAMA Awards",
                ProgramPreset = "award-show",
                OutputContainer = "auto",
                Collage = new CollageSettings { Grid = "5x4", Theme = "cinema" },
                Sources = [new EventSource { DisplayName = "MAMA.mp4", Segments = [seg] }]
            };
            ProjectStorage.Save(doc, tmp);
            ProjectStorage.Save(doc, tmp); // creates .bak
            Assert.True(File.Exists(tmp + ".bak"));

            var loaded = ProjectStorage.Load(tmp);
            Assert.Equal("2026 MAMA Awards", loaded.EventName);
            Assert.Equal("auto", loaded.OutputContainer);
            Assert.Equal("에스파", loaded.Sources[0].Segments[0].ArtistAliases);
            Assert.Equal("KBS2", loaded.Sources[0].Segments[0].CustomMetadata["NETWORK"]);

            // Verify DefaultAutoSavePath and UTF-8 no-BOM serialization
            Assert.EndsWith("autosave-session.autocutproj", ProjectStorage.DefaultAutoSavePath);
            var rawBytes = File.ReadAllBytes(tmp);
            Assert.False(rawBytes.Length >= 3 && rawBytes[0] == 0xEF && rawBytes[1] == 0xBB && rawBytes[2] == 0xBF);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
            if (File.Exists(tmp + ".bak")) File.Delete(tmp + ".bak");
        }
    }

    [Fact]
    public void AppSettingsStorageRoundTripsWithoutBomAndToleratesBomInput()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"autocut-settings-{Guid.NewGuid():N}.json");
        try
        {
            var settings = new AppSettings
            {
                IsDarkTheme = false,
                LanguageCode = "en-US",
                PythonExecutablePath = "/usr/local/bin/python3",
                PipMirrorUrl = "https://pypi.tuna.tsinghua.edu.cn/simple",
                DefaultOutputDirectory = "/tmp/out",
                DefaultProgramPreset = "inkigayo",
                DefaultContainer = "mp4",
                DefaultVideoCodec = "h264",
                DefaultAudioCodec = "aac",
                IsMetadataDrawerOpen = true,
                LeftRailWidth = 280,
                TimelineHeight = 148
            };
            AppSettingsStorage.Save(settings, tmp);
            var bytes = File.ReadAllBytes(tmp);
            Assert.False(bytes.Length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF);

            var loaded = AppSettingsStorage.Load(tmp);
            Assert.False(loaded.IsDarkTheme);
            Assert.Equal("en-US", loaded.LanguageCode);
            Assert.Equal("inkigayo", loaded.DefaultProgramPreset);
            Assert.Equal(280, loaded.LeftRailWidth);
            Assert.Equal(148, loaded.TimelineHeight);

            // Simulate BOM-prefixed settings file
            var withBom = new byte[] { 0xEF, 0xBB, 0xBF }.Concat(bytes).ToArray();
            File.WriteAllBytes(tmp, withBom);
            var loadedBom = AppSettingsStorage.Load(tmp);
            Assert.Equal("en-US", loadedBom.LanguageCode);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }
}
