namespace ServeurIa.Core.Engines;

[System.Text.Json.Serialization.JsonConverter(typeof(System.Text.Json.Serialization.JsonStringEnumConverter))]
public enum RuntimeKind
{
    Dotnet,
    PythonVenv,
    Native,
}

/// <summary>
/// Parsed <c>engine.yaml</c>, which sits next to each engine. <c>Installed</c> is false for a manifest that only
/// ships with the brain (its models can be fetched, but the engine itself still has to be installed).
/// </summary>
public sealed record EngineManifest(
    string Id,
    string Module,
    string Version,
    EngineRuntime Runtime,
    EngineRequirements Requirements,
    IReadOnlyDictionary<string, EngineProfile> Profiles,
    IReadOnlyList<ModelSpec> Models,
    string EngineDir = "",
    bool Installed = true);

/// <summary>Command and working dir may contain {engineDir} {modelsDir} {dataDir} {socket}.</summary>
public sealed record EngineRuntime(
    RuntimeKind Kind,
    IReadOnlyList<string> Command,
    string? WorkingDir,
    IReadOnlyDictionary<string, string> Env);

public sealed record GpuRange(int Min, int Max);

public sealed record EngineRequirements(
    GpuRange Gpus,
    int VramMibPerGpu,
    int HostRamMib,
    string? MinComputeCapability,
    int StartupTimeoutSeconds,
    int MaxConcurrency = 1,
    int? IdleTimeoutSeconds = null)
{
    public bool PreferAvailableGpus { get; init; }

    public bool SupportsStandby { get; init; }

    /// <summary>Extra VRAM needed for wake-up, excluding allocations retained during standby.</summary>
    public int? StandbyWakeVramMibPerGpu { get; init; }

    /// <summary>VRAM held by the engine's CUDA context while its weights are in RAM.</summary>
    public int StandbyResidentVramMibPerGpu { get; init; }
}

/// <summary>Extra command-line arguments for a profile.</summary>
public sealed record EngineProfile(IReadOnlyList<string> Args);

public sealed record ModelSpec(string Id, string Repo, string Revision, ModelLicense License, IReadOnlyList<ModelFile> Files);

public sealed record ModelLicense(string Id, string? Url);

public sealed record ModelFile(string Path, long Bytes, string Sha256);
