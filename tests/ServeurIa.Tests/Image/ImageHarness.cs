using System.Buffers.Binary;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Image;

/// <summary>
/// The whole brain on a simulated two-card host with the real FakeEngine as the engine of a <c>fake-image</c> model (and of a
/// <c>fake-video</c> one, for the rules between the two modules). Every PNG the fake engine writes holds the request it
/// received in a <c>tEXt</c> chunk, see <see cref="EchoAsync"/>.
/// </summary>
internal sealed class ImageBrain : IDisposable
{
    public ImageBrain()
    {
        Factory = new BrainFactory(configure: s => s.AddSingleton<IHostProbe>(new FakeHostProbe(2)));
        Write("fake-image", "image");
        Write("fake-video", "video");
    }

    public BrainFactory Factory { get; }

    public IScheduler Scheduler => Factory.Services.GetRequiredService<IScheduler>();

    /// <summary>The folder where the brain keeps files in flight; empty once a generation is over.</summary>
    public string ScratchDir => Path.Combine(Factory.DataDir, "media", "library", "tmp");

    public void Dispose() => Factory.Dispose();

    /// <summary>Declares an engine of <paramref name="module"/> with one model (<paramref name="model"/>, else the engine id).</summary>
    internal void Write(string id, string module, string? model = null)
    {
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        var dir = Path.Combine(Factory.EnginesDir, id);
        Directory.CreateDirectory(dir);
        File.WriteAllText(
            Path.Combine(dir, "engine.yaml"),
            $$"""
            id: {{id}}
            module: {{module}}
            version: 0.1.0
            runtime:
              kind: dotnet
              command: ["dotnet", "{{bin}}/ServeurIa.FakeEngine.dll", "--socket", "{socket}"]
              workingDir: "{{bin}}"
            requirements:
              gpus: { min: 0, max: 1 }
              vramMibPerGpu: 0
              hostRamMib: 256
              startupTimeoutSeconds: 30
            profiles:
              normal: { args: [] }
            models:
              - id: {{model ?? id}}
                repo: test/{{id}}
                revision: main
                license: { id: mit }
                files:
                  - { path: weights.bin, bytes: 1, sha256: "0000000000000000000000000000000000000000000000000000000000000000" }
            """);
    }

    public async Task<HttpClient> UserAsync(HttpClient admin, string name)
    {
        await Factory.CreateAccountAsync(admin, name);
        return await Factory.LoginAsync(name);
    }

    public static async Task<JsonElement> StartAsync(HttpClient client, object body) =>
        await VideoBrain.Json(await client.PostAsJsonAsync("/api/image/generations", body), HttpStatusCode.Accepted);

    /// <summary>Polls a generation until it reaches <paramref name="state"/>.</summary>
    public static async Task<JsonElement> WaitAsync(HttpClient client, Guid id, string state = "Succeeded")
    {
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(
                async () =>
                {
                    last = await client.GetFromJsonAsync<JsonElement>($"/api/image/generations/{id}");
                    return last.GetProperty("state").GetString() == state;
                },
                seconds: 90),
            $"never reached {state}: {last}");
        return last;
    }

    public static async Task<JsonElement> GetAsync(HttpClient client, Guid id) =>
        await client.GetFromJsonAsync<JsonElement>($"/api/image/generations/{id}");

    public static Guid[] MediaIds(JsonElement generation) => [.. generation.GetProperty("mediaIds").EnumerateArray().Select(m => m.GetGuid())];

    public async Task<bool> WaitUntilLeasesAreFreeAsync() =>
        await BrainFactory.WaitUntil(() => Task.FromResult(Scheduler.Snapshot.Instances.Count > 0 && Scheduler.Snapshot.Instances.All(i => i.Leases == 0)));

    /// <summary>What the fake engine received for an image, read back from the <c>echo</c> chunk of the PNG.</summary>
    public static async Task<JsonElement> EchoAsync(HttpClient client, Guid mediaId)
    {
        var bytes = await client.GetByteArrayAsync($"/api/media/{mediaId}");
        for (var pos = 8; pos + 12 <= bytes.Length;)
        {
            var length = BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(pos));
            if (Encoding.ASCII.GetString(bytes, pos + 4, 4) == "tEXt")
            {
                var data = bytes.AsSpan(pos + 8, length);
                return JsonDocument.Parse(data[(data.IndexOf((byte)0) + 1)..].ToArray()).RootElement.Clone();
            }

            pos += 12 + length;
        }

        throw new InvalidOperationException("no echo chunk in the PNG");
    }

    /// <summary>A valid 1x1 PNG, written to a temporary file.</summary>
    public static async Task<string> TempPngAsync(string name = "ref.png")
    {
        var path = Path.Combine(Directory.CreateTempSubdirectory("sia-image-").FullName, name);
        await File.WriteAllBytesAsync(path, Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="));
        return path;
    }
}
