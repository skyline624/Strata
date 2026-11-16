using System.Text.Json;
using ServeurIa.Modules.Video;

namespace ServeurIa.Tests.Video;

/// <summary>
/// The C# composer against what the Python original (<c>ref2va.py</c>) answers for the same content.
/// <c>ref2va-samples.json</c> comes from <c>gen_ref2va_samples.py</c>.
/// </summary>
public sealed class Ref2VaParityTests
{
    private static readonly JsonSerializerOptions Web = new(JsonSerializerDefaults.Web);

    public static TheoryData<string> Names()
    {
        var data = new TheoryData<string>();
        foreach (var sample in Samples())
        {
            data.Add(sample.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static List<JsonElement> Samples() =>
        [.. JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Video", "ref2va-samples.json"))).RootElement.EnumerateArray()];

    [Theory]
    [MemberData(nameof(Names))]
    public void TheComposedPromptIsTheOneThePythonOriginalWrites(string name)
    {
        var sample = Samples().Single(s => s.GetProperty("name").GetString() == name);
        var request = sample.GetProperty("request").Deserialize<Ref2VaRequest>(Web)!;

        if (sample.TryGetProperty("error", out var code))
        {
            var error = Assert.Throws<Ref2VaException>(() => Ref2Va.Compose(request));
            Assert.Equal(code.GetString(), error.Code);
            return;
        }

        var result = Ref2Va.Compose(request);

        Assert.Equal(sample.GetProperty("prompt").GetString(), result.Prompt);
        var labels = sample.GetProperty("labels");
        Assert.Equal(labels.GetProperty("references").Deserialize<string[]>(), result.Labels.References);
        Assert.Equal(labels.GetProperty("elements").Deserialize<string[]>(), result.Labels.Elements);
        Assert.Equal(labels.GetProperty("characters").Deserialize<Dictionary<string, string>>(), result.Labels.Characters);
    }

    [Fact]
    public void TheSamplesCoverTheMainBranches()
    {
        var all = string.Concat(Samples().Select(s => s.TryGetProperty("prompt", out var p) ? p.GetString() : s.GetProperty("error").GetString()));

        // structure + character + element, a continuation, a pair of characters and every error the composer raises on the way
        Assert.Contains("[video continuation + reference generation]", all);
        Assert.Contains("It is not in <Video 1>", all);
        Assert.Contains("never boxy", all);
        Assert.Contains("overall_soundscape", all);
        Assert.Contains("non_diegetic_music", all);
        Assert.Contains("field_required", all);
        Assert.Contains("multiple_structures", all);
        Assert.Contains("structure_not_video", all);
        Assert.Contains("duplicate_character", all);
    }

    [Fact]
    public void ACharacterReferenceIsNotSupportedAndAnUnknownRoleListsTheRoles()
    {
        var character = new Ref2VaRequest("a", "b", "c", References: [new Ref2VaReference("/x.png", false, "character", "x")]);
        var unknown = new Ref2VaRequest("a", "b", "c", References: [new Ref2VaReference("/x.png", false, "hero", "x")]);

        Assert.Equal("unsupported_role", Assert.Throws<Ref2VaException>(() => Ref2Va.Compose(character)).Code);
        var error = Assert.Throws<Ref2VaException>(() => Ref2Va.Compose(unknown));
        Assert.Equal("unknown_role", error.Code);
        Assert.Equal(["structure", "decor", "style"], (string[])error.Details["roles"]!);
    }
}
