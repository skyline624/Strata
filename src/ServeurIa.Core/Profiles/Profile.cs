using System.Globalization;
using System.Text.RegularExpressions;

namespace ServeurIa.Core.Profiles;

/// <summary>
/// A way of using the host. <see cref="AllowedEngines"/> maps a GPU index ("0", "1"...) or "any" to the
/// engine ids that may use that card ("*" = every engine). An explicit index wins over "any"; a card with
/// no entry at all is forbidden. Engines that need no card are never restricted.
/// </summary>
public sealed partial record Profile(
    string Name,
    string EngineArgsProfile,
    IReadOnlyDictionary<string, IReadOnlyList<string>> AllowedEngines)
{
    public const string Any = "any";
    public const string Wildcard = "*";
    public const string DefaultName = "normal";

    public static Profile Normal { get; } = new(
        DefaultName,
        DefaultName,
        new Dictionary<string, IReadOnlyList<string>> { [Any] = [Wildcard] });

    public bool Allows(string engineId, int gpuIndex)
    {
        var rule = AllowedEngines.TryGetValue(gpuIndex.ToString(CultureInfo.InvariantCulture), out var explicitRule)
            ? explicitRule
            : AllowedEngines.GetValueOrDefault(Any);
        return rule is not null && (rule.Contains(Wildcard) || rule.Contains(engineId));
    }

    public bool AllowsAll(string engineId, IEnumerable<int> gpuIndexes) => gpuIndexes.All(g => Allows(engineId, g));

    /// <summary>Returns the problems of this profile; empty when valid.</summary>
    public IReadOnlyList<string> Validate()
    {
        var errors = new List<string>();
        if (!NamePattern().IsMatch(Name ?? ""))
        {
            errors.Add($"profile name '{Name}' must match [a-z0-9][a-z0-9_-]{{0,39}}");
        }

        if (string.IsNullOrWhiteSpace(EngineArgsProfile))
        {
            errors.Add("engineArgsProfile is required");
        }

        foreach (var key in AllowedEngines.Keys)
        {
            if (key != Any && !(int.TryParse(key, NumberStyles.None, CultureInfo.InvariantCulture, out var i) && i >= 0))
            {
                errors.Add($"allowedEngines key '{key}' must be 'any' or a GPU index");
            }
        }

        return errors;
    }

    [GeneratedRegex("^[a-z0-9][a-z0-9_-]{0,39}$")]
    private static partial Regex NamePattern();
}
