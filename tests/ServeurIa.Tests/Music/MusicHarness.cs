using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Music;

/// <summary>
/// The whole brain on a simulated two-card host with the real FakeEngine as its LLM engine (the drafting talks to it). The tracks
/// of the tests are tones made with ffmpeg, so a test that needs audio skips itself when ffmpeg is missing.
/// </summary>
internal sealed class MusicBrain : IDisposable
{
    private readonly string _enginesDir = Directory.CreateTempSubdirectory("sia-music-engines-").FullName;

    public MusicBrain(Action<IServiceCollection>? configure = null)
    {
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        Directory.CreateDirectory(Path.Combine(_enginesDir, "fake"));
        File.WriteAllText(
            Path.Combine(_enginesDir, "fake", "engine.yaml"),
            $$"""
            id: fake-engine
            module: llm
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
            models: []
            """);
        Factory = new BrainFactory(
            enginesDir: _enginesDir,
            configure: s =>
            {
                s.AddSingleton<IHostProbe>(new FakeHostProbe(2));
                configure?.Invoke(s);
            });
        Dir = Directory.CreateTempSubdirectory("sia-music-").FullName;
    }

    public BrainFactory Factory { get; }

    /// <summary>Where the test files (tones, pictures, folders) are made.</summary>
    public string Dir { get; }

    public IScheduler Scheduler => Factory.Services.GetRequiredService<IScheduler>();

    public void Dispose()
    {
        Factory.Dispose();
        foreach (var dir in new[] { _enginesDir, Dir })
        {
            try
            {
                Directory.Delete(dir, recursive: true);
            }
            catch (IOException)
            {
                // Best effort.
            }
        }
    }

    public async Task<bool> WaitUntilLeasesAreFreeAsync() =>
        await BrainFactory.WaitUntil(() => Task.FromResult(Scheduler.Snapshot.Instances.Count > 0 && Scheduler.Snapshot.Instances.All(i => i.Leases == 0)));

    // ---- files ----

    /// <summary>A sine tone of the given length and pitch (the extension chooses the format); two pitches or lengths give two library files.</summary>
    public async Task<string> ToneAsync(string name, double seconds, int hertz = 220)
    {
        var path = Path.Combine(Dir, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await RunAsync("ffmpeg", ["-y", "-v", "error", "-f", "lavfi", "-i", $"sine=frequency={hertz}:duration={seconds.ToString(CultureInfo.InvariantCulture)}", path]);
        return path;
    }

    /// <summary>A still picture (colour bars) as a PNG.</summary>
    public async Task<string> PictureAsync(string name, int width = 320, int height = 180)
    {
        var path = Path.Combine(Dir, name);
        await RunAsync("ffmpeg", ["-y", "-v", "error", "-f", "lavfi", "-i", $"testsrc=size={width}x{height}:rate=1:duration=1", "-frames:v", "1", path]);
        return path;
    }

    /// <summary>A short silent-less clip (picture and tone) of the given size.</summary>
    public async Task<string> ClipAsync(string name, double seconds, int width = 160, int height = 90)
    {
        var path = Path.Combine(Dir, name);
        await VideoBrain.MakeClipAsync(path, seconds, width, height, audio: false);
        return path;
    }

    public static async Task<string> RunAsync(string exe, IEnumerable<string> args)
    {
        var psi = new ProcessStartInfo(exe) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
        foreach (var arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = Process.Start(psi)!;
        var error = process.StandardError.ReadToEndAsync();
        var output = await process.StandardOutput.ReadToEndAsync();
        await process.WaitForExitAsync();
        Assert.True(process.ExitCode == 0, await error);
        return output;
    }

    // ---- API ----

    public static async Task<JsonElement> CreateAsync(HttpClient client, string name = "My playlist", object? extra = null)
    {
        var body = new Dictionary<string, object?> { ["name"] = name };
        foreach (var property in extra?.GetType().GetProperties() ?? [])
        {
            body[property.Name] = property.GetValue(extra);
        }

        return await VideoBrain.Json(await client.PostAsJsonAsync("/api/music/playlists", body), HttpStatusCode.Created);
    }

    public static Task<JsonElement> GetAsync(HttpClient client, Guid id) => client.GetFromJsonAsync<JsonElement>($"/api/music/playlists/{id}");

    /// <summary>Uploads audio files to the import route; <c>trackId</c> makes them takes of one track.</summary>
    public static async Task<JsonElement> ImportAsync(HttpClient client, Guid playlistId, IEnumerable<(string Name, string Path)> files, Guid? trackId = null, HttpStatusCode expected = HttpStatusCode.OK)
    {
        using var form = new MultipartFormDataContent();
        foreach (var (name, path) in files)
        {
            form.Add(new ByteArrayContent(await File.ReadAllBytesAsync(path)), "files", name);
        }

        if (trackId is { } id)
        {
            form.Add(new StringContent(id.ToString()), "trackId");
        }

        return await VideoBrain.Json(await client.PostAsync($"/api/music/playlists/{playlistId}/tracks/import", form), expected);
    }

    public static async Task<JsonElement> PostAsync(HttpClient client, string url, object? body = null, HttpStatusCode expected = HttpStatusCode.OK) =>
        await VideoBrain.Json(await client.PostAsJsonAsync(url, body), expected);

    public static async Task<JsonElement> PutAsync(HttpClient client, string url, object body, HttpStatusCode expected = HttpStatusCode.OK) =>
        await VideoBrain.Json(await client.PutAsJsonAsync(url, body), expected);

    public static async Task<JsonElement> PatchAsync(HttpClient client, string url, object body, HttpStatusCode expected = HttpStatusCode.OK) =>
        await VideoBrain.Json(await client.PatchAsync(url, JsonContent.Create(body)), expected);

    /// <summary>Imports a file into the library (the shared <c>/api/media</c> route) and returns its id.</summary>
    public static Task<Guid> LibraryAsync(HttpClient client, string path) => VideoBrain.ImportAsync(client, path);

    /// <summary>Titles of the tracks, in order.</summary>
    public static string[] Titles(JsonElement tracks) => [.. tracks.EnumerateArray().Select(t => t.GetProperty("title").GetString()!)];

    /// <summary>Polls a job of the playlist ("assembly", "video" or "draft") until it reaches <paramref name="state"/>.</summary>
    public static async Task<JsonElement> WaitAsync(HttpClient client, Guid id, string job, string state = "Succeeded")
    {
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(
                async () =>
                {
                    last = await GetAsync(client, id);
                    return Job(last, job).GetProperty("state").GetString() == state;
                },
                seconds: 90),
            $"{job} never reached {state}: {last}");
        return last;
    }

    public static JsonElement Job(JsonElement playlist, string job) => job switch
    {
        "assembly" => playlist.GetProperty("assembly").GetProperty("job"),
        "video" => playlist.GetProperty("publication").GetProperty("video"),
        _ => playlist.GetProperty("publication").GetProperty("draft"),
    };

    /// <summary>Downloads a library file and probes it.</summary>
    public async Task<JsonElement> ProbeMediaAsync(HttpClient client, Guid mediaId, string extension)
    {
        var path = Path.Combine(Dir, $"{mediaId:N}{extension}");
        await File.WriteAllBytesAsync(path, await client.GetByteArrayAsync($"/api/media/{mediaId}"));
        return await VideoBrain.ProbeAsync(path);
    }

    public static JsonElement Stream(JsonElement probe, string type) =>
        probe.GetProperty("streams").EnumerateArray().First(s => s.GetProperty("codec_type").GetString() == type);

    public static double Duration(JsonElement probe) =>
        double.Parse(probe.GetProperty("format").GetProperty("duration").GetString()!, CultureInfo.InvariantCulture);

    /// <summary>A playlist with one track per tone, each with its tone as retained take.</summary>
    public async Task<(Guid Id, Guid[] Tracks, Guid[] Media)> PlaylistOfTonesAsync(HttpClient client, string name, string extension, params (string Title, double Seconds, int Hertz)[] tones)
    {
        var playlist = await CreateAsync(client, name);
        var id = playlist.GetProperty("id").GetGuid();
        var files = new List<(string, string)>();
        for (var i = 0; i < tones.Length; i++)
        {
            files.Add(($"{i + 1:00} - {tones[i].Title}.{extension}", await ToneAsync($"{name}-{i}.{extension}", tones[i].Seconds, tones[i].Hertz)));
        }

        var imported = await ImportAsync(client, id, files);
        var tracks = imported.GetProperty("tracks").EnumerateArray().Select(t => t.GetProperty("id").GetGuid()).ToArray();
        var media = imported.GetProperty("imported").EnumerateArray().Select(t => t.GetProperty("mediaId").GetGuid()).ToArray();
        return (id, tracks, media);
    }
}
