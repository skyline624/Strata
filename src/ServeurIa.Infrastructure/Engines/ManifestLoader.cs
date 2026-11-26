using System.Text.RegularExpressions;
using ServeurIa.Core.Engines;
using YamlDotNet.Core;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace ServeurIa.Infrastructure.Engines;

/// <summary>Outcome of loading a manifest: the manifest, or every validation error found.</summary>
public sealed record ManifestResult(EngineManifest? Manifest, IReadOnlyList<string> Errors)
{
    public bool IsValid => Manifest is not null;
}

/// <summary>Reads and validates <c>engine.yaml</c> (camelCase keys).</summary>
public static partial class ManifestLoader
{
    private static readonly IDeserializer Yaml = new DeserializerBuilder()
        .WithNamingConvention(CamelCaseNamingConvention.Instance)
        .Build();

    public static ManifestResult LoadFile(string path) => Parse(File.ReadAllText(path));

    public static ManifestResult Parse(string yaml)
    {
        ManifestDto? dto;
        try
        {
            dto = Yaml.Deserialize<ManifestDto?>(yaml);
        }
        catch (YamlException e)
        {
            return new ManifestResult(null, [$"invalid YAML: {e.Message}"]);
        }

        if (dto is null)
        {
            return new ManifestResult(null, ["manifest is empty"]);
        }

        var errors = new List<string>();
        var manifest = Validate(dto, errors);
        return errors.Count > 0 ? new ManifestResult(null, errors) : new ManifestResult(manifest, []);
    }

    private static EngineManifest Validate(ManifestDto dto, List<string> errors)
    {
        if (string.IsNullOrWhiteSpace(dto.Id))
        {
            errors.Add("id is required");
        }
        else if (!IdPattern().IsMatch(dto.Id))
        {
            errors.Add($"id '{dto.Id}' must match [a-z0-9-]+");
        }

        Require(dto.Module, "module", errors);
        Require(dto.Version, "version", errors);

        var runtime = dto.Runtime;
        var kind = RuntimeKind.Native;
        if (runtime is null)
        {
            errors.Add("runtime is required");
        }
        else
        {
            kind = (runtime.Kind?.ToLowerInvariant()) switch
            {
                "dotnet" => RuntimeKind.Dotnet,
                "python-venv" => RuntimeKind.PythonVenv,
                "native" => RuntimeKind.Native,
                var other => AddKindError(other, errors),
            };
            if (runtime.Command is not { Count: > 0 } || runtime.Command.Any(string.IsNullOrWhiteSpace))
            {
                errors.Add("runtime.command must be a non-empty list of non-empty strings");
            }
        }

        var req = dto.Requirements ?? new RequirementsDto();
        var gpus = req.Gpus ?? new GpusDto();
        if (gpus.Min < 0)
        {
            errors.Add("requirements.gpus.min must be >= 0");
        }

        if (gpus.Min > gpus.Max)
        {
            errors.Add($"requirements.gpus.min ({gpus.Min}) must be <= max ({gpus.Max})");
        }

        if (req.VramMibPerGpu < 0)
        {
            errors.Add("requirements.vramMibPerGpu must be >= 0");
        }

        if (req.HostRamMib < 0)
        {
            errors.Add("requirements.hostRamMib must be >= 0");
        }

        if (req.StartupTimeoutSeconds <= 0)
        {
            errors.Add("requirements.startupTimeoutSeconds must be > 0");
        }

        if (req.MaxConcurrency < 1)
        {
            errors.Add("requirements.maxConcurrency must be >= 1");
        }

        if (req.IdleTimeoutSeconds is < 0)
        {
            errors.Add("requirements.idleTimeoutSeconds must be >= 0 (0 = never unload)");
        }

        if (req.StandbyWakeVramMibPerGpu is { } wake && (wake <= 0 || wake > req.VramMibPerGpu))
        {
            errors.Add("requirements.standbyWakeVramMibPerGpu must be positive and no larger than vramMibPerGpu");
        }

        if (req.StandbyResidentVramMibPerGpu < 0 || req.StandbyResidentVramMibPerGpu > req.VramMibPerGpu)
        {
            errors.Add("requirements.standbyResidentVramMibPerGpu must be between zero and vramMibPerGpu");
        }

        if (req.MinComputeCapability is { } cc && !ComputeCapabilityPattern().IsMatch(cc))
        {
            errors.Add($"requirements.minComputeCapability '{cc}' must look like 8.6");
        }

        var profiles = new Dictionary<string, EngineProfile>();
        foreach (var (name, profile) in dto.Profiles ?? [])
        {
            profiles[name] = new EngineProfile(profile?.Args ?? []);
        }

        var models = new List<ModelSpec>();
        for (var i = 0; i < (dto.Models?.Count ?? 0); i++)
        {
            models.Add(ValidateModel(dto.Models![i], $"models[{i}]", errors));
        }

        return new EngineManifest(
            dto.Id ?? "",
            dto.Module ?? "",
            dto.Version ?? "",
            new EngineRuntime(kind, runtime?.Command ?? [], runtime?.WorkingDir, runtime?.Env ?? []),
            new EngineRequirements(new GpuRange(gpus.Min, gpus.Max), req.VramMibPerGpu, req.HostRamMib, req.MinComputeCapability, req.StartupTimeoutSeconds, req.MaxConcurrency, req.IdleTimeoutSeconds)
            {
                PreferAvailableGpus = req.PreferAvailableGpus,
                SupportsStandby = req.SupportsStandby,
                StandbyWakeVramMibPerGpu = req.StandbyWakeVramMibPerGpu,
                StandbyResidentVramMibPerGpu = req.StandbyResidentVramMibPerGpu,
            },
            profiles,
            models);
    }

    private static ModelSpec ValidateModel(ModelDto? m, string at, List<string> errors)
    {
        m ??= new ModelDto();
        Require(m.Id, $"{at}.id", errors);
        Require(m.Repo, $"{at}.repo", errors);
        Require(m.Revision, $"{at}.revision", errors);
        Require(m.License?.Id, $"{at}.license.id", errors);

        var files = new List<ModelFile>();
        if (m.Files is not { Count: > 0 })
        {
            errors.Add($"{at}.files must not be empty");
        }

        for (var i = 0; i < (m.Files?.Count ?? 0); i++)
        {
            var f = m.Files![i] ?? new FileDto();
            var fileAt = $"{at}.files[{i}]";
            Require(f.Path, $"{fileAt}.path", errors);
            if (f.Bytes <= 0)
            {
                errors.Add($"{fileAt}.bytes must be > 0");
            }

            if (f.Sha256 is null || !Sha256Pattern().IsMatch(f.Sha256))
            {
                errors.Add($"{fileAt}.sha256 must be 64 hex characters");
            }

            files.Add(new ModelFile(f.Path ?? "", f.Bytes, f.Sha256 ?? ""));
        }

        return new ModelSpec(m.Id ?? "", m.Repo ?? "", m.Revision ?? "", new ModelLicense(m.License?.Id ?? "", m.License?.Url), files);
    }

    private static void Require(string? value, string field, List<string> errors)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            errors.Add($"{field} is required");
        }
    }

    private static RuntimeKind AddKindError(string? kind, List<string> errors)
    {
        errors.Add(kind is null
            ? "runtime.kind is required (dotnet | python-venv | native)"
            : $"runtime.kind '{kind}' is unknown (dotnet | python-venv | native)");
        return RuntimeKind.Native;
    }

    [GeneratedRegex("^[a-z0-9-]+$")]
    private static partial Regex IdPattern();

    [GeneratedRegex(@"^\d+\.\d+$")]
    private static partial Regex ComputeCapabilityPattern();

    [GeneratedRegex("^[0-9a-fA-F]{64}$")]
    private static partial Regex Sha256Pattern();

    // YamlDotNet needs mutable types; these never leave the loader.
    private sealed class ManifestDto
    {
        public string? Id { get; set; }

        public string? Module { get; set; }

        public string? Version { get; set; }

        public RuntimeDto? Runtime { get; set; }

        public RequirementsDto? Requirements { get; set; }

        public Dictionary<string, ProfileDto?>? Profiles { get; set; }

        public List<ModelDto?>? Models { get; set; }
    }

    private sealed class RuntimeDto
    {
        public string? Kind { get; set; }

        public List<string>? Command { get; set; }

        public string? WorkingDir { get; set; }

        public Dictionary<string, string>? Env { get; set; }
    }

    private sealed class GpusDto
    {
        public int Min { get; set; }

        public int Max { get; set; }
    }

    private sealed class RequirementsDto
    {
        public GpusDto? Gpus { get; set; }

        public int VramMibPerGpu { get; set; }

        public int HostRamMib { get; set; }

        public string? MinComputeCapability { get; set; }

        public int StartupTimeoutSeconds { get; set; } = 120;

        public int MaxConcurrency { get; set; } = 1;

        public int? IdleTimeoutSeconds { get; set; }

        public bool PreferAvailableGpus { get; set; }

        public bool SupportsStandby { get; set; }

        public int? StandbyWakeVramMibPerGpu { get; set; }

        public int StandbyResidentVramMibPerGpu { get; set; }
    }

    private sealed class ProfileDto
    {
        public List<string>? Args { get; set; }
    }

    private sealed class ModelDto
    {
        public string? Id { get; set; }

        public string? Repo { get; set; }

        public string? Revision { get; set; }

        public LicenseDto? License { get; set; }

        public List<FileDto?>? Files { get; set; }
    }

    private sealed class LicenseDto
    {
        public string? Id { get; set; }

        public string? Url { get; set; }
    }

    private sealed class FileDto
    {
        public string? Path { get; set; }

        public long Bytes { get; set; }

        public string? Sha256 { get; set; }
    }
}
