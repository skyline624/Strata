namespace ServeurIa.Core.Engines;

public enum RuntimeKind
{
    Dotnet,
    PythonVenv,
    Native,
}

/// <summary>Parsed <c>engine.yaml</c>, which sits next to each engine.</summary>
public sealed record EngineManifest(
    string Id,
    string Module,
    string Version,
    EngineRuntime Runtime,
    EngineRequirements Requirements,
    IReadOnlyDictionary<string, EngineProfile> Profiles,
    IReadOnlyList<ModelSpec> Models);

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
    int StartupTimeoutSeconds);

/// <summary>Extra command-line arguments for a profile.</summary>
public sealed record EngineProfile(IReadOnlyList<string> Args);

public sealed record ModelSpec(string Id, string Repo, string Revision, ModelLicense License, IReadOnlyList<ModelFile> Files);

public sealed record ModelLicense(string Id, string? Url);

public sealed record ModelFile(string Path, long Bytes, string Sha256);
