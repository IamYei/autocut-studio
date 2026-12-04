using AutoCut.Core.Edition;
using AutoCut.Core.Models;
using AutoCut.Core.Services;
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
        Assert.Equal("", external.DefaultReleaseTag);

        Assert.True(internalEd.IsInternal);
        Assert.True(internalEd.EnableModelTrainingTools);
        Assert.Equal("buguibgi", internalEd.DefaultReleaseTag);

        var extPresets = NamingEngine.GetPresets(external);
        var intPresets = NamingEngine.GetPresets(internalEd);
        Assert.True(intPresets.Count > extPresets.Count);
        Assert.DoesNotContain(extPresets, p => p.IsInternalOnly);
        Assert.Contains(intPresets, p => p.IsInternalOnly);
    }

    [Fact]
    public void NamingEngineRendersBroadcastAndDetectsBatchDuplicates()
    {
        var src = new EventSource
        {
            FilePath = "261120 KBS2 뮤직뱅크 1315회.ts",
            BroadcastPrefix = "261120 KBS2 뮤직뱅크",
            ResolutionLabel = "1080i",
            FieldOrder = "tt"
        };
        var s1 = new SegmentItem { Id = "award-01", Kind = "award", Artist = "NCT DREAM", FilenameLabel = "1위 수상" };
        var s2 = new SegmentItem { Id = "award-02", Kind = "award", Artist = "NCT DREAM", FilenameLabel = "1위 수상" };

        var (name, err) = NamingEngine.Render(
            src, s1, "mpeg2-smart", "aac",
            "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}",
            releaseTag: "buguibgi");
        Assert.Null(err);
        Assert.Equal("261120 KBS2 뮤직뱅크 NCT DREAM - 1위 수상 1080i.MPEG2.AAC-buguibgi.mkv", name);

        var batch = NamingEngine.PreviewBatch(
            src, [s1, s2], "mpeg2-smart", "aac",
            "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}",
            outputDirectory: null, releaseTag: "buguibgi");
        Assert.False(batch[0].HasConflict);
        Assert.True(batch[1].HasConflict);
    }

    [Fact]
    public void ProjectStorageRoundTripsAtomicallyWithBackup()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"autocut-proj-{Guid.NewGuid():N}.autocutproj");
        try
        {
            var doc = new ProjectDocument
            {
                EventName = "2026 MAMA Awards",
                ProgramPreset = "award-show",
                Collage = new CollageSettings { Grid = "5x4", Theme = "cinema" }
            };
            ProjectStorage.Save(doc, tmp);
            ProjectStorage.Save(doc, tmp); // creates .bak
            Assert.True(File.Exists(tmp + ".bak"));

            var loaded = ProjectStorage.Load(tmp);
            Assert.Equal("2026 MAMA Awards", loaded.EventName);
            Assert.Equal("award-show", loaded.ProgramPreset);
            Assert.Equal("5x4", loaded.Collage.Grid);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
            if (File.Exists(tmp + ".bak")) File.Delete(tmp + ".bak");
        }
    }
}
