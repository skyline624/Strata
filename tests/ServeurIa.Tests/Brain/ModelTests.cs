using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Models;

namespace ServeurIa.Tests.Brain;

public class ModelTests
{
    private const string FilePath = "weights/model.bin";
    private static readonly byte[] Content = RandomNumberGenerator.GetBytes(300_000);

    [Fact]
    public async Task DownloadNeedsAnAcceptedLicenceThenVerifiesAndInstallsTheFile()
    {
        await using var server = await FileServer.StartAsync(Content);
        using var factory = new BrainFactory(server.BaseUrl, Manifest(Hash(Content)));
        using var admin = await factory.AdminAsync();

        var listed = (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("items")[0];
        Assert.False(listed.GetProperty("licenseAccepted").GetBoolean());
        Assert.Equal("None", listed.GetProperty("state").GetString());

        var refused = await admin.PostAsync("/api/models/test-engine/tiny/download", null);
        Assert.Equal(HttpStatusCode.Conflict, refused.StatusCode);
        Assert.Empty(server.Requests);

        Assert.Equal(HttpStatusCode.OK, (await admin.PostAsync("/api/models/test-engine/tiny/accept-license", null)).StatusCode);
        var started = await admin.PostAsync("/api/models/test-engine/tiny/download", null);
        Assert.Equal(HttpStatusCode.Accepted, started.StatusCode);
        await WaitForTaskAsync(admin, (await BrainFactory.Json(started)).GetProperty("taskId").GetGuid(), "Succeeded");

        var path = Path.Combine(factory.ModelsDir, "tiny", "weights", "model.bin");
        Assert.Equal(Content, await File.ReadAllBytesAsync(path));
        Assert.False(File.Exists(path + ".part"));
        var model = (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("items")[0];
        Assert.Equal("Ready", model.GetProperty("state").GetString());
        Assert.True(model.GetProperty("licenseAccepted").GetBoolean());
        Assert.Equal("Downloaded", model.GetProperty("files")[0].GetProperty("source").GetString());
        Assert.Equal("/acme/tiny/resolve/abc123/weights/model.bin", server.Requests.Single().Path);

        var disk = (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("disk");
        Assert.Equal(Content.Length, disk.GetProperty("usedBytes").GetInt64());
        Assert.Equal(factory.ModelsDir, disk.GetProperty("modelsDir").GetString());
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        Assert.Contains("\"state\":\"Ready\"", await admin.GetStringAsync("/api/models/test-engine/tiny/events", timeout.Token)); // settled: one message, then the stream ends
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync("/api/models/test-engine/nope/events")).StatusCode);

        var json = await factory.Services.GetRequiredService<IModelStore>().WriteModelsJsonAsync("test-engine", "tiny", default);
        Assert.Equal(path, JsonDocument.Parse(await File.ReadAllTextAsync(json!)).RootElement.GetProperty(FilePath).GetString());
    }

    [Fact]
    public async Task AWrongSha256FailsTheModelAndKeepsNoFile()
    {
        await using var server = await FileServer.StartAsync(Content);
        using var factory = new BrainFactory(server.BaseUrl, Manifest(new string('a', 64)));
        using var admin = await factory.AdminAsync();
        await admin.PostAsync("/api/models/test-engine/tiny/accept-license", null);

        var started = await admin.PostAsync("/api/models/test-engine/tiny/download", null);
        var task = await WaitForTaskAsync(admin, (await BrainFactory.Json(started)).GetProperty("taskId").GetGuid(), "Failed");

        Assert.Contains("sha256 mismatch", task.GetProperty("error").GetString());
        var model = (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("items")[0];
        Assert.Equal("Failed", model.GetProperty("state").GetString());
        Assert.Contains("sha256 mismatch", model.GetProperty("files")[0].GetProperty("error").GetString());
        Assert.Empty(Directory.EnumerateFiles(factory.ModelsDir, "*", SearchOption.AllDirectories));
    }

    [Fact]
    public async Task ADownloadResumesAPartialFileWithARangeRequest()
    {
        await using var server = await FileServer.StartAsync(Content);
        using var factory = new BrainFactory(server.BaseUrl, Manifest(Hash(Content)));
        using var admin = await factory.AdminAsync();
        await admin.PostAsync("/api/models/test-engine/tiny/accept-license", null);
        var part = Path.Combine(factory.ModelsDir, "tiny", "weights", "model.bin.part");
        Directory.CreateDirectory(Path.GetDirectoryName(part)!);
        await File.WriteAllBytesAsync(part, Content[..100_000]);

        var started = await admin.PostAsync("/api/models/test-engine/tiny/download", null);
        await WaitForTaskAsync(admin, (await BrainFactory.Json(started)).GetProperty("taskId").GetGuid(), "Succeeded");

        Assert.Equal("bytes=100000-", server.Requests.Single().Range);
        Assert.Equal(Content, await File.ReadAllBytesAsync(Path.Combine(factory.ModelsDir, "tiny", "weights", "model.bin")));
    }

    [Fact]
    public async Task ImportRegistersLocalFilesWithoutCopyingThenHashesInTheBackground()
    {
        using var factory = new BrainFactory(manifest: Manifest(Hash(Content)));
        using var admin = await factory.AdminAsync();
        var local = Path.Combine(factory.Dir, "existing", "weights.gguf");
        Directory.CreateDirectory(Path.GetDirectoryName(local)!);
        await File.WriteAllBytesAsync(local, Content);

        var response = await admin.PostAsJsonAsync("/api/models/import", new { engineId = "test-engine", modelId = "tiny", fileMap = new Dictionary<string, string> { [FilePath] = local } });
        Assert.Equal(HttpStatusCode.Accepted, response.StatusCode);
        await WaitForTaskAsync(admin, (await BrainFactory.Json(response)).GetProperty("taskId").GetGuid(), "Succeeded");

        var model = (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("items")[0];
        Assert.Equal("Ready", model.GetProperty("state").GetString());
        var file = model.GetProperty("files")[0];
        Assert.Equal("Imported", file.GetProperty("source").GetString());
        Assert.Equal(local, file.GetProperty("localPath").GetString());
        // Engines read {modelsDir}/{model id}/{file}: a link to the original, never a copy (where links are allowed).
        var link = new FileInfo(Path.Combine(factory.ModelsDir, "tiny", "weights", "model.bin"));
        Assert.True(!link.Exists || link.LinkTarget == local);
        var json = await factory.Services.GetRequiredService<IModelStore>().WriteModelsJsonAsync("test-engine", "tiny", default);
        Assert.Equal(local, JsonDocument.Parse(await File.ReadAllTextAsync(json!)).RootElement.GetProperty(FilePath).GetString());
    }

    [Fact]
    public async Task ImportOfAnAlternativeFileKeepsItsOwnSizeAndHash()
    {
        using var factory = new BrainFactory(manifest: Manifest(Hash(Content)));
        using var admin = await factory.AdminAsync();
        var local = Path.Combine(factory.Dir, "remix.gguf");
        await File.WriteAllBytesAsync(local, [.. Content, 1, 2, 3]);
        var request = new { engineId = "test-engine", modelId = "tiny", fileMap = new Dictionary<string, string> { [FilePath] = local } };

        var refused = await admin.PostAsJsonAsync("/api/models/import", request);
        var response = await admin.PostAsJsonAsync("/api/models/import", new { request.engineId, request.modelId, request.fileMap, alternatives = new[] { FilePath } });
        await WaitForTaskAsync(admin, (await BrainFactory.Json(response)).GetProperty("taskId").GetGuid(), "Succeeded");

        Assert.Equal(HttpStatusCode.UnprocessableEntity, refused.StatusCode);
        Assert.Equal("Ready", (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("items")[0].GetProperty("state").GetString());
        var json = await factory.Services.GetRequiredService<IModelStore>().WriteModelsJsonAsync("test-engine", "tiny", default);
        Assert.Equal(local, JsonDocument.Parse(await File.ReadAllTextAsync(json!)).RootElement.GetProperty(FilePath).GetString());
    }

    [Fact]
    public async Task ImportOfAFileWithTheWrongHashEndsFailed()
    {
        using var factory = new BrainFactory(manifest: Manifest(new string('b', 64)));
        using var admin = await factory.AdminAsync();
        var local = Path.Combine(factory.Dir, "weights.gguf");
        await File.WriteAllBytesAsync(local, Content);

        var response = await admin.PostAsJsonAsync("/api/models/import", new { engineId = "test-engine", modelId = "tiny", fileMap = new Dictionary<string, string> { [FilePath] = local } });
        await WaitForTaskAsync(admin, (await BrainFactory.Json(response)).GetProperty("taskId").GetGuid(), "Failed");

        Assert.Equal("Failed", (await admin.GetFromJsonAsync<JsonElement>("/api/models")).GetProperty("items")[0].GetProperty("state").GetString());
        Assert.True(File.Exists(local));
    }

    [Fact]
    public async Task ImportAndDownloadRejectBadRequests()
    {
        using var factory = new BrainFactory(manifest: Manifest(Hash(Content)));
        using var admin = await factory.AdminAsync();
        var shortFile = Path.Combine(factory.Dir, "short.bin");
        await File.WriteAllBytesAsync(shortFile, Content[..10]);

        var wrongSize = await admin.PostAsJsonAsync("/api/models/import", new { engineId = "test-engine", modelId = "tiny", fileMap = new Dictionary<string, string> { [FilePath] = shortFile } });
        var missing = await admin.PostAsJsonAsync("/api/models/import", new { engineId = "test-engine", modelId = "tiny", fileMap = new Dictionary<string, string> { [FilePath] = Path.Combine(factory.Dir, "nope.bin") } });
        var unknownFile = await admin.PostAsJsonAsync("/api/models/import", new { engineId = "test-engine", modelId = "tiny", fileMap = new Dictionary<string, string> { ["other.bin"] = shortFile } });
        var unknownModel = await admin.PostAsync("/api/models/test-engine/nope/accept-license", null);

        Assert.Equal(HttpStatusCode.UnprocessableEntity, wrongSize.StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, missing.StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, unknownFile.StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, unknownModel.StatusCode);
    }

    private static string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));

    private static string Manifest(string sha256) => $$"""
        id: test-engine
        module: llm
        version: 0.0.1
        runtime:
          kind: native
          command: ["engine"]
        requirements:
          gpus: { min: 0, max: 1 }
          startupTimeoutSeconds: 5
        models:
          - id: tiny
            repo: acme/tiny
            revision: abc123
            license: { id: acme-1.0, url: "https://example.com/license" }
            files:
              - { path: {{FilePath}}, bytes: {{Content.Length}}, sha256: {{sha256}} }
        """;

    private static async Task<JsonElement> WaitForTaskAsync(HttpClient client, Guid id, string expectedState)
    {
        JsonElement last = default;
        await BrainFactory.WaitUntil(async () =>
        {
            last = await client.GetFromJsonAsync<JsonElement>($"/api/tasks/{id}");
            return last.GetProperty("state").GetString() is "Succeeded" or "Failed" or "Cancelled";
        });
        Assert.Equal(expectedState, last.GetProperty("state").GetString());
        return last;
    }

    /// <summary>Serves one file the way the hub does (<c>/{repo}/resolve/{revision}/{path}</c>), with Range support.</summary>
    private sealed class FileServer : IAsyncDisposable
    {
        private readonly WebApplication _app;

        private FileServer(WebApplication app, string baseUrl, ConcurrentQueue<Request> requests)
        {
            _app = app;
            BaseUrl = baseUrl;
            Requests = requests;
        }

        public string BaseUrl { get; }

        public ConcurrentQueue<Request> Requests { get; }

        public static async Task<FileServer> StartAsync(byte[] content)
        {
            var requests = new ConcurrentQueue<Request>();
            var builder = WebApplication.CreateSlimBuilder();
            builder.WebHost.UseUrls("http://127.0.0.1:0");
            var app = builder.Build();
            app.MapGet("/{**path}", (HttpContext ctx) =>
            {
                requests.Enqueue(new Request(ctx.Request.Path.Value!, ctx.Request.Headers.Range.ToString()));
                return Results.File(content, "application/octet-stream", enableRangeProcessing: true);
            });
            await app.StartAsync();
            return new FileServer(app, app.Urls.First(), requests);
        }

        public async ValueTask DisposeAsync() => await _app.DisposeAsync();

        public sealed record Request(string Path, string Range);
    }
}
