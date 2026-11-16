using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ServeurIa.Brain.Endpoints;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Tests.Brain;

/// <summary>The shared LoRA store: the card keys the console reads (<c>step</c>, <c>recommendedWeight</c>, <c>note</c>), and the stage keys of generation tasks.</summary>
public sealed class LoraTests
{
    private static JsonElement Card(JsonElement? card, string file) => JsonDocument.Parse(LoraEndpoints.NormalizeCard(card, file)).RootElement;

    private static JsonElement Parse(string json) => JsonDocument.Parse(json).RootElement.Clone();

    [Theory]
    [InlineData("zq7vex-h3-1000.safetensors", "1000")]
    [InlineData("/data/loras/zq7vex-h3-3000.safetensors", "3000")]
    [InlineData("lora_000002000.safetensors", "2000")]
    [InlineData("style-step1500.safetensors", "1500")]
    public void TheStepIsReadFromTheEndOfTheFileNameWhenTheCardGivesNone(string file, string step) =>
        Assert.Equal(step, Card(null, file).GetProperty("step").GetString());

    [Theory]
    [InlineData("mine.safetensors")]
    [InlineData("v2.safetensors")]
    [InlineData("model2024.safetensors")]
    [InlineData("zero-0000.safetensors")]
    public void NoStepIsMadeUpFromAFileNameWithoutOne(string file) =>
        Assert.False(Card(null, file).TryGetProperty("step", out _));

    [Fact]
    public void TheCardKeysAreCoercedToTheirTypeAndFreeKeysAreKept()
    {
        var card = Card(Parse("""{"step":2000,"recommendedWeight":"0.8","note":"soft edges","trigger":"zq7vex"}"""), "x-3000.safetensors");

        Assert.Equal("2000", card.GetProperty("step").GetString());
        Assert.Equal(0.8, card.GetProperty("recommendedWeight").GetDouble());
        Assert.Equal("soft edges", card.GetProperty("note").GetString());
        Assert.Equal("zq7vex", card.GetProperty("trigger").GetString());
        Assert.Equal("1500", Card(Parse("""{"step":"1500"}"""), "x-3000.safetensors").GetProperty("step").GetString());
        Assert.Equal(1.2, Card(Parse("""{"recommendedWeight":1.2,"note":null}"""), "x.safetensors").GetProperty("recommendedWeight").GetDouble());
    }

    [Theory]
    [InlineData("""{"step":true}""")]
    [InlineData("""{"step":{"n":1}}""")]
    [InlineData("""{"recommendedWeight":"strong"}""")]
    [InlineData("""{"recommendedWeight":[1]}""")]
    [InlineData("""{"note":5}""")]
    [InlineData("""[1,2]""")]
    public void ACardWithTheWrongTypesIsRefused(string json) =>
        Assert.Equal(400, Assert.Throws<MediaException>(() => LoraEndpoints.NormalizeCard(Parse(json), "x.safetensors")).Status);

    [Fact]
    public async Task ImportedAndUploadedLorasCarryTheCardToTheConsole()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var dir = Directory.CreateTempSubdirectory("sia-lora-").FullName;
        var path = Path.Combine(dir, "zq7vex-h3-2000.safetensors");
        await File.WriteAllBytesAsync(path, new byte[32]);

        var imported = await BrainFactory.Json(await admin.PostAsJsonAsync("/api/loras/import", new { path, card = new { recommendedWeight = 0.8, note = "the hero" } }));
        var card = imported.GetProperty("lora").GetProperty("card");
        Assert.Equal("2000", card.GetProperty("step").GetString());
        Assert.Equal(0.8, card.GetProperty("recommendedWeight").GetDouble());
        Assert.Equal("the hero", card.GetProperty("note").GetString());

        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(new byte[16]), "file", "ink-1500.safetensors" },
            { new StringContent("""{"step":"2500"}"""), "card" },
        };
        var uploaded = await BrainFactory.Json(await admin.PostAsync("/api/loras", form));
        Assert.Equal("2500", uploaded.GetProperty("card").GetProperty("step").GetString());
        using var plain = new MultipartFormDataContent { { new ByteArrayContent(new byte[16]), "file", "wash-1500.safetensors" } };
        Assert.Equal("1500", (await BrainFactory.Json(await admin.PostAsync("/api/loras", plain))).GetProperty("card").GetProperty("step").GetString());

        var listed = await admin.GetFromJsonAsync<JsonElement[]>("/api/loras") ?? [];
        Assert.Equal(3, listed.Length);
        Assert.Equal("2000", listed.Single(l => l.GetProperty("source").GetString() == "imported").GetProperty("card").GetProperty("step").GetString());

        var bad = await admin.PostAsJsonAsync("/api/loras/import", new { name = "bad", path, card = new { note = 5 } });
        Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
    }

    [Fact]
    public void TheStageOfAGenerationTaskIsEncodeDenoiseNOfNDecodeMux()
    {
        Assert.Equal((3, "encode"), GenerationStages.Map(0, 1, "encode"));
        Assert.Equal((8, "denoise 0/20"), GenerationStages.Map(0, 20, "denoise"));
        Assert.Equal((48, "denoise 10/20"), GenerationStages.Map(10, 20, "denoise"));
        Assert.Equal((88, "denoise 20/20"), GenerationStages.Map(20, 20, "DENOISE"));
        Assert.Equal((88, "decode"), GenerationStages.Map(0, 2, "decode"));
        Assert.Equal((92, "decode"), GenerationStages.Map(1, 2, "decode"));
        Assert.Equal((99, "mux"), GenerationStages.Map(1, 1, "mux"));
        // out of range or unknown: still a place on the bar
        Assert.Equal((88, "denoise 20/20"), GenerationStages.Map(25, 20, "denoise"));
        Assert.Equal((3, "other"), GenerationStages.Map(0, 0, "other"));
    }
}
