namespace AutoCut.Core.Edition;

public enum AppEdition
{
    External,
    Internal
}

public sealed record EditionProfile(
    AppEdition Edition,
    string AppDisplayName,
    string BadgeText,
    string DefaultReleaseTag,
    bool EnableModelTrainingTools,
    bool EnableRawDiagnostics,
    bool EnableExperimentalDetectors,
    bool EnableInternalNamingPresets,
    bool EnforceStrictPublicLicenseHints,
    bool EnableRecordXBridge = false)
{
    public static EditionProfile Current { get; } = Create(
#if AUTOCUT_INTERNAL
        AppEdition.Internal
#else
        AppEdition.External
#endif
    );

    public bool IsInternal => Edition == AppEdition.Internal;

    public static EditionProfile Create(AppEdition edition) => edition switch
    {
        AppEdition.Internal => new EditionProfile(
            Edition: AppEdition.Internal,
            AppDisplayName: "AutoCut Studio · Internal",
            BadgeText: "INTERNAL",
            DefaultReleaseTag: "buguibgi",
            EnableModelTrainingTools: true,
            EnableRawDiagnostics: true,
            EnableExperimentalDetectors: true,
            EnableInternalNamingPresets: true,
            EnforceStrictPublicLicenseHints: false,
            EnableRecordXBridge: true),
        _ => new EditionProfile(
            Edition: AppEdition.External,
            AppDisplayName: "AutoCut Studio",
            BadgeText: "STUDIO",
            DefaultReleaseTag: "",
            EnableModelTrainingTools: false,
            EnableRawDiagnostics: false,
            EnableExperimentalDetectors: false,
            EnableInternalNamingPresets: false,
            EnforceStrictPublicLicenseHints: true,
            EnableRecordXBridge: false),
    };
}
