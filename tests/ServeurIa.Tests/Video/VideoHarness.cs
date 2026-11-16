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

namespace ServeurIa.Tests.Video;

/// <summary>Skips itself when ffmpeg and ffprobe are not on the PATH.</summary>
public sealed class FfmpegFactAttribute : FactAttribute
{
    private static readonly Lazy<bool> Present = new(() => Runs("ffmpeg") && Runs("ffprobe"));

    public FfmpegFactAttribute()
    {
        if (!Present.Value)
        {
            Skip = "ffmpeg and ffprobe are not on the PATH";
        }
    }

    private static bool Runs(string exe)
    {
        try
        {
            using var process = Process.Start(new ProcessStartInfo(exe, "-version") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true });
            process!.StandardOutput.ReadToEnd();
            process.WaitForExit();
            return process.ExitCode == 0;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return false;
        }
    }
}

/// <summary>
/// The whole brain on a simulated two-card host with the real FakeEngine as the engine of a <c>fake-video</c> model. The fake
/// engine answers with its fixture MP4 followed by a box that holds the request it received.
/// </summary>
internal sealed class VideoBrain : IDisposable
{
    public VideoBrain()
    {
        Factory = new BrainFactory(configure: s => s.AddSingleton<IHostProbe>(new FakeHostProbe(2)));
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        var dir = Path.Combine(Factory.EnginesDir, "fake-video");
        Directory.CreateDirectory(dir);
        File.WriteAllText(
            Path.Combine(dir, "engine.yaml"),
            $$"""
            id: fake-video
            module: video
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
              - id: fake-video
                repo: test/fake-video
                revision: main
                license: { id: mit }
                files:
                  - { path: weights.bin, bytes: 1, sha256: "0000000000000000000000000000000000000000000000000000000000000000" }
            """);
    }

    public BrainFactory Factory { get; }

    public IScheduler Scheduler => Factory.Services.GetRequiredService<IScheduler>();

    public static string Fixture => Path.Combine(FakeEngineProcess.BinDir, "fixture.mp4");

    public void Dispose() => Factory.Dispose();

    public async Task<HttpClient> UserAsync(HttpClient admin, string name)
    {
        await Factory.CreateAccountAsync(admin, name);
        return await Factory.LoginAsync(name);
    }

    public static async Task<JsonElement> Json(HttpResponseMessage response, HttpStatusCode? expected = null)
    {
        var text = await response.Content.ReadAsStringAsync();
        Assert.True(expected is null ? response.IsSuccessStatusCode : response.StatusCode == expected, $"{(int)response.StatusCode}: {text}");
        return JsonDocument.Parse(text).RootElement.Clone();
    }

    public static async Task<JsonElement> StartAsync(HttpClient client, object body) =>
        await Json(await client.PostAsJsonAsync("/api/video/sequences", body), HttpStatusCode.Accepted);

    /// <summary>Polls a sequence or montage (<paramref name="kind"/> is the route) until it reaches <paramref name="state"/>.</summary>
    public static async Task<JsonElement> WaitAsync(HttpClient client, Guid id, string state = "Succeeded", string kind = "sequences")
    {
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(
                async () =>
                {
                    last = await client.GetFromJsonAsync<JsonElement>($"/api/video/{kind}/{id}");
                    return last.GetProperty("state").GetString() == state;
                },
                seconds: 90),
            $"never reached {state}: {last}");
        return last;
    }

    public async Task<bool> WaitUntilLeasesAreFreeAsync() =>
        await BrainFactory.WaitUntil(() => Task.FromResult(Scheduler.Snapshot.Instances.Count > 0 && Scheduler.Snapshot.Instances.All(i => i.Leases == 0)));

    public static async Task<HttpResponseMessage> UploadAsync(HttpClient client, string path, string? name = null)
    {
        using var form = new MultipartFormDataContent();
        form.Add(new ByteArrayContent(await File.ReadAllBytesAsync(path)), "file", name ?? Path.GetFileName(path));
        return await client.PostAsync("/api/media", form);
    }

    public static async Task<Guid> ImportAsync(HttpClient client, string path, string? name = null) =>
        (await Json(await UploadAsync(client, path, name))).GetProperty("id").GetGuid();

    /// <summary>Makes a test clip with ffmpeg: colour bars of the given size, with a sine tone unless <paramref name="audio"/> is false.</summary>
    public static async Task MakeClipAsync(string path, double seconds, int width, int height, bool audio = true)
    {
        var duration = seconds.ToString(CultureInfo.InvariantCulture);
        List<string> args = ["-y", "-v", "error", "-f", "lavfi", "-i", $"testsrc=size={width}x{height}:rate=24:duration={duration}"];
        if (audio)
        {
            args.AddRange(["-f", "lavfi", "-i", $"sine=frequency=440:duration={duration}"]);
        }

        args.AddRange(["-c:v", "libx264", "-pix_fmt", "yuv420p"]);
        if (audio)
        {
            args.AddRange(["-c:a", "aac", "-shortest"]);
        }

        args.Add(path);
        await RunAsync("ffmpeg", args);
    }

    public static Task MakeToneAsync(string path, double seconds) =>
        RunAsync("ffmpeg", ["-y", "-v", "error", "-f", "lavfi", "-i", $"sine=frequency=220:duration={seconds.ToString(CultureInfo.InvariantCulture)}", path]);

    /// <summary>ffprobe of a file: <c>streams</c> and <c>format</c>.</summary>
    public static async Task<JsonElement> ProbeAsync(string path) =>
        JsonDocument.Parse(await RunAsync("ffprobe", ["-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])).RootElement.Clone();

    private static async Task<string> RunAsync(string exe, IEnumerable<string> args)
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
}
