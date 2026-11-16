using System.Globalization;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Settings;
using YamlDotNet.Core;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace ServeurIa.Infrastructure.Profiles;

/// <summary>Profiles and enabled modules, stored in <see cref="ISettingsStore"/> (keys <c>profiles</c>, <c>activeProfile</c>, <c>modules</c>).</summary>
public sealed class ProfileService(ISettingsStore settings) : IProfileService, IDisposable
{
    public const string ProfilesKey = "profiles";
    public const string ActiveProfileKey = "activeProfile";
    public const string ModulesKey = "modules";

    private static readonly ISerializer YamlOut = new SerializerBuilder()
        .WithNamingConvention(CamelCaseNamingConvention.Instance)
        .ConfigureDefaultValuesHandling(DefaultValuesHandling.OmitNull)
        .Build();

    private static readonly IDeserializer YamlIn = new DeserializerBuilder()
        .WithNamingConvention(CamelCaseNamingConvention.Instance)
        .Build();

    private readonly SemaphoreSlim _gate = new(1, 1);
    private List<Profile>? _profiles;
    private string _active = Profile.DefaultName;

    public event Action? ActiveChanged;

    public async Task<IReadOnlyList<Profile>> ListAsync(CancellationToken ct)
    {
        await _gate.WaitAsync(ct);
        try
        {
            await LoadAsync(ct);
            return [.. _profiles!];
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<Profile?> GetAsync(string name, CancellationToken ct) =>
        (await ListAsync(ct)).FirstOrDefault(p => p.Name == name);

    public async Task<Profile> GetActiveAsync(CancellationToken ct)
    {
        await _gate.WaitAsync(ct);
        try
        {
            await LoadAsync(ct);
            return _profiles!.First(p => p.Name == _active);
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task SaveAsync(Profile profile, CancellationToken ct)
    {
        Validate(profile);
        bool activeTouched;
        await _gate.WaitAsync(ct);
        try
        {
            await LoadAsync(ct);
            var index = _profiles!.FindIndex(p => p.Name == profile.Name);
            if (index < 0)
            {
                _profiles.Add(profile);
            }
            else
            {
                _profiles[index] = profile;
            }

            await settings.SetAsync(ProfilesKey, _profiles, ct);
            activeTouched = profile.Name == _active;
        }
        finally
        {
            _gate.Release();
        }

        if (activeTouched)
        {
            ActiveChanged?.Invoke();
        }
    }

    public async Task<bool> DeleteAsync(string name, CancellationToken ct)
    {
        await _gate.WaitAsync(ct);
        try
        {
            await LoadAsync(ct);
            if (name == _active)
            {
                throw new InvalidOperationException($"profile '{name}' is active; activate another one first");
            }

            if (_profiles!.RemoveAll(p => p.Name == name) == 0)
            {
                return false;
            }

            await settings.SetAsync(ProfilesKey, _profiles, ct);
            return true;
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task SetActiveAsync(string name, CancellationToken ct)
    {
        await _gate.WaitAsync(ct);
        try
        {
            await LoadAsync(ct);
            if (_profiles!.All(p => p.Name != name))
            {
                throw new KeyNotFoundException($"unknown profile '{name}'");
            }

            _active = name;
            await settings.SetAsync(ActiveProfileKey, name, ct);
        }
        finally
        {
            _gate.Release();
        }

        ActiveChanged?.Invoke();
    }

    public Task<IReadOnlyList<string>?> GetEnabledModulesAsync(CancellationToken ct) =>
        settings.GetAsync<IReadOnlyList<string>>(ModulesKey, ct);

    public Task SetEnabledModulesAsync(IReadOnlyList<string>? modules, CancellationToken ct)
    {
        if (modules is not null && modules.Any(string.IsNullOrWhiteSpace))
        {
            throw new ArgumentException("module ids must not be blank");
        }

        return settings.SetAsync(ModulesKey, modules is null ? null : modules.Distinct().Order(StringComparer.Ordinal).ToList(), ct);
    }

    public async Task<string> ExportYamlAsync(CancellationToken ct)
    {
        var profiles = await ListAsync(ct);
        var active = await GetActiveAsync(ct);
        var modules = await GetEnabledModulesAsync(ct);
        return YamlOut.Serialize(new ConfigDto
        {
            Modules = modules?.ToList(),
            ActiveProfile = active.Name,
            Profiles = [.. profiles.Select(ToDto)],
        });
    }

    public async Task ImportYamlAsync(string yaml, CancellationToken ct)
    {
        ConfigDto? dto;
        try
        {
            dto = YamlIn.Deserialize<ConfigDto?>(yaml);
        }
        catch (YamlException e)
        {
            throw new ArgumentException($"invalid YAML: {e.Message}");
        }

        var profiles = dto?.Profiles?.Select(FromDto).ToList() ?? [];
        if (profiles.Count == 0)
        {
            throw new ArgumentException("the configuration must define at least one profile");
        }

        foreach (var p in profiles)
        {
            Validate(p);
        }

        if (profiles.Select(p => p.Name).Distinct().Count() != profiles.Count)
        {
            throw new ArgumentException("profile names must be unique");
        }

        var active = dto!.ActiveProfile ?? profiles[0].Name;
        if (profiles.All(p => p.Name != active))
        {
            throw new ArgumentException($"activeProfile '{active}' is not among the profiles");
        }

        await SetEnabledModulesAsync(dto.Modules, ct);
        await _gate.WaitAsync(ct);
        try
        {
            _profiles = profiles;
            _active = active;
            await settings.SetAsync(ProfilesKey, profiles, ct);
            await settings.SetAsync(ActiveProfileKey, active, ct);
        }
        finally
        {
            _gate.Release();
        }

        ActiveChanged?.Invoke();
    }

    public void Dispose() => _gate.Dispose();

    private static void Validate(Profile profile)
    {
        if (profile.Validate() is { Count: > 0 } errors)
        {
            throw new ArgumentException(string.Join("; ", errors));
        }
    }

    /// <summary>Loads from the store on first use and creates the default profile on first start. Call with the gate held.</summary>
    private async Task LoadAsync(CancellationToken ct)
    {
        if (_profiles is not null)
        {
            return;
        }

        var stored = await settings.GetAsync<List<Profile>>(ProfilesKey, ct);
        if (stored is not { Count: > 0 })
        {
            stored = [Profile.Normal];
            await settings.SetAsync(ProfilesKey, stored, ct);
        }

        var active = await settings.GetAsync<string>(ActiveProfileKey, ct);
        _active = active is not null && stored.Any(p => p.Name == active) ? active : stored[0].Name;
        _profiles = stored;
    }

    private static ProfileDto ToDto(Profile p) => new()
    {
        Name = p.Name,
        EngineArgsProfile = p.EngineArgsProfile,
        AllowedEngines = p.AllowedEngines
            .OrderBy(kv => kv.Key == Profile.Any ? -1 : int.Parse(kv.Key, CultureInfo.InvariantCulture))
            .ToDictionary(kv => kv.Key, kv => kv.Value.ToList()),
    };

    private static Profile FromDto(ProfileDto d) => new(
        d.Name ?? "",
        d.EngineArgsProfile ?? Profile.DefaultName,
        (d.AllowedEngines ?? []).ToDictionary(kv => kv.Key, kv => (IReadOnlyList<string>)(kv.Value ?? [])));

    // YamlDotNet needs mutable types; they never leave this class.
    private sealed class ConfigDto
    {
        public List<string>? Modules { get; set; }

        public string? ActiveProfile { get; set; }

        public List<ProfileDto>? Profiles { get; set; }
    }

    private sealed class ProfileDto
    {
        public string? Name { get; set; }

        public string? EngineArgsProfile { get; set; }

        public Dictionary<string, List<string>>? AllowedEngines { get; set; }
    }
}
