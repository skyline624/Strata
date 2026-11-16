using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Hosting;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;
using ServeurIa.Tests.Brain;
using Xunit.Abstractions;

namespace ServeurIa.Tests.Audio;

/// <summary>Skips itself when the models or recordings are not on this machine.</summary>
public sealed class VoiceModelsFactAttribute : FactAttribute
{
    public VoiceModelsFactAttribute() => Skip = VoiceEngineModelTests.SkipReason;
}

/// <summary>
/// The real voice engine (Parakeet, pyannote, ERes2Net) behind the real scheduler, on CPU. Skipped unless
/// <c>SERVEURIA_MODELS_DIR</c> (an ASCII path: espeak cannot open accented ones, use a junction) holds the models and
/// <c>VOICE_TEST_AUDIO_DIR</c> the VoxMind recordings. Also needs <c>ffmpeg</c> on the PATH. See docs/audio-calibration.md.
/// </summary>
[Trait("Category", "Models")]
public sealed class VoiceEngineModelTests(ITestOutputHelper output) : IDisposable
{
    private BrainFactory? _factory;

    public void Dispose() => _factory?.Dispose();

    private static string? ModelsDir => Environment.GetEnvironmentVariable("SERVEURIA_MODELS_DIR") is { Length: > 0 } d ? d : null;

    private static string? AudioDir => Environment.GetEnvironmentVariable("VOICE_TEST_AUDIO_DIR") is { Length: > 0 } d ? d : null;

    public static string? SkipReason =>
        ModelsDir is null || AudioDir is null
            ? "set SERVEURIA_MODELS_DIR and VOICE_TEST_AUDIO_DIR to run the voice engine model tests"
            : !File.Exists(Path.Combine(ModelsDir, "parakeet-tdt-0.6b-v3-int8", "encoder-model.int8.onnx")) ? $"models missing in {ModelsDir}"
            : !File.Exists(VoiceDll) ? $"build the voice engine first ({VoiceDll})"
            : null;

    private static string VoiceDll
    {
        get
        {
            // .../tests/ServeurIa.Tests/bin/<config>/<tfm>/
            var tfm = new DirectoryInfo(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar));
            var repo = tfm.Parent!.Parent!.Parent!.Parent!.Parent!.FullName;
            return Path.Combine(repo, "modules", "audio", "engines", "voice", "ServeurIa.Engines.Voice", "bin", tfm.Parent!.Name, tfm.Name, "ServeurIa.Engines.Voice.dll");
        }
    }

    private const double ClipSeconds = 3.0;

    private static string Wav(string name) => Path.Combine(AudioDir!, name);

    private async Task<HttpClient> StartAsync()
    {
        _factory = new BrainFactory(configure: s =>
        {
            s.AddSingleton<IHostProbe>(new FakeHostProbe(1));
            // The supervisor hands the engine this folder as SERVEURIA_MODELS_DIR.
            s.PostConfigure<BrainOptions>(o => o.ModelsDir = ModelsDir);
        });
        var dir = Path.Combine(_factory.EnginesDir, "voice");
        Directory.CreateDirectory(dir);
        var bin = Path.GetDirectoryName(VoiceDll)!.Replace('\\', '/');
        File.WriteAllText(Path.Combine(dir, "engine.yaml"), $$"""
            id: voice
            module: audio
            version: 0.1.0
            runtime:
              kind: dotnet
              command: ["dotnet", "{{bin}}/ServeurIa.Engines.Voice.dll", "--socket", "{socket}"]
              workingDir: "{{bin}}"
              env:
                SERVEURIA_MODELS_DIR: "{{ModelsDir!.Replace('\\', '/')}}"
                VOICE_ONNX_PROVIDER: cpu
            requirements:
              gpus: { min: 0, max: 0 }
              vramMibPerGpu: 0
              hostRamMib: 1024
              startupTimeoutSeconds: 300
            profiles:
              normal: { args: [] }
            models: []
            """);
        return await _factory.AdminAsync();
    }

    private static async Task<JsonElement> RunAsync(HttpClient client, string file, params (string, string)[] fields)
    {
        using var form = new MultipartFormDataContent { { new ByteArrayContent(await File.ReadAllBytesAsync(Wav(file))), "file", file } };
        foreach (var (k, v) in fields)
        {
            form.Add(new StringContent(v), k);
        }

        var accepted = await client.PostAsync("/api/audio/transcriptions", form);
        Assert.Equal(HttpStatusCode.Accepted, accepted.StatusCode);
        var id = (await accepted.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("transcriptionId").GetGuid();
        JsonElement last = default;
        var done = await BrainFactory.WaitUntil(
            async () =>
            {
                last = await client.GetFromJsonAsync<JsonElement>($"/api/audio/transcriptions/{id}");
                return last.GetProperty("status").GetString() is "Succeeded" or "Failed";
            },
            seconds: 600);
        Assert.True(done, "timeout");
        Assert.True(last.GetProperty("status").GetString() == "Succeeded", last.ToString());
        return last;
    }

    [VoiceModelsFact]
    public async Task TheRealPipelineFindsTwoSpeakersAndRecognisesAKnownVoice()
    {
        using var client = await StartAsync();

        var first = await RunAsync(client, "3-two-speakers-en.wav");

        var speakers = first.GetProperty("speakers").EnumerateArray().ToList();
        var turns = first.GetProperty("turns").EnumerateArray().ToList();
        output.WriteLine(string.Join('\n', turns.Select(t => $"{t.GetProperty("speaker").GetString()} [{t.GetProperty("start").GetDouble():0.0}-{t.GetProperty("end").GetDouble():0.0}] {t.GetProperty("text").GetString()}")));
        output.WriteLine(string.Join(", ", speakers.Select(s => $"{s.GetProperty("label").GetString()} {s.GetProperty("speechSeconds").GetDouble():0.0}s")));
        Assert.Equal("en", first.GetProperty("language").GetString());
        Assert.Equal(2, speakers.Count);
        Assert.All(speakers, s => Assert.True(s.GetProperty("canLearn").GetBoolean()));
        Assert.Equal(2, turns.Select(t => t.GetProperty("speaker").GetString()).Where(s => s is not null).Distinct().Count());

        var id = first.GetProperty("id").GetGuid();
        var label = speakers[0].GetProperty("label").GetString();
        (await client.PutAsJsonAsync($"/api/audio/transcriptions/{id}/speakers/{label}", new { name = "Speaker One", addPrint = true, consent = true })).EnsureSuccessStatusCode();

        var again = await RunAsync(client, "3-two-speakers-en.wav");
        var known = again.GetProperty("speakers").EnumerateArray().Where(s => s.GetProperty("personId").ValueKind != JsonValueKind.Null).ToList();

        // the same recording: its speaker 0 is the print, the other voice must stay anonymous
        var match = Assert.Single(known);
        Assert.Equal(label, match.GetProperty("label").GetString());
        Assert.True(match.GetProperty("score").GetDouble() > 0.95);
    }

    /// <summary>
    /// Calibration of the recognition threshold and margin for ERes2Net embeddings, on the three VoxMind recordings.
    /// Genuine pair: the first half and the second half (in time) of one speaker's speech, embedded separately, which is
    /// how a stored print meets a later recording. Impostor pair: halves of two different speakers. Clips of 3 s are
    /// reported too (the hardest case). Prints the distributions; asserts the defaults of <see cref="AudioOptions"/> separate them.
    /// </summary>
    [VoiceModelsFact]
    public async Task TheDefaultThresholdAndMarginSeparateGenuineFromImpostorVoices()
    {
        using var client = await StartAsync();
        var account = await _factory!.AccountIdAsync("admin");
        var engine = _factory.Services.GetRequiredService<AudioEngineClient>();
        var temp = Directory.CreateTempSubdirectory("sia-cal-").FullName;
        var halves = new List<(string Speaker, float[] Vector)>();
        var clips = new List<(string Speaker, float[] Vector)>();
        try
        {
            foreach (var file in new[] { "0-four-speakers-zh.wav", "2-two-speakers-en.wav", "3-two-speakers-en.wav" })
            {
                var analysis = await engine.AnalyzeAsync(account, ServeurIa.Core.Scheduling.WorkPriority.Interactive, Wav(file), null, true, null, null, default);
                foreach (var group in analysis.Diarization!.Turns.GroupBy(t => t.Speaker))
                {
                    var segments = group.OrderBy(t => t.Start).Select(t => (t.Start, t.End)).ToList();
                    var half = segments.Sum(t => t.End - t.Start) / 2;
                    var first = new List<(double Start, double End)>();
                    var second = new List<(double Start, double End)>();
                    var acc = 0.0;
                    foreach (var segment in segments)
                    {
                        (acc < half ? first : second).Add(segment);
                        acc += segment.End - segment.Start;
                    }

                    foreach (var part in new[] { first, second }.Where(p => p.Sum(x => x.End - x.Start) >= 3))
                    {
                        halves.Add(($"{file}/{group.Key}", await EmbedAsync(engine, account, Wav(file), part, temp)));
                    }

                    var pieces = segments
                        .SelectMany(t => Enumerable.Range(0, (int)((t.End - t.Start) / ClipSeconds)).Select(i => t.Start + (i * ClipSeconds)))
                        .Take(10);
                    foreach (var start in pieces)
                    {
                        clips.Add(($"{file}/{group.Key}", await EmbedAsync(engine, account, Wav(file), [(start, start + ClipSeconds)], temp)));
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }

        var (genuine, impostor) = Pairs(halves);
        var (clipGenuine, clipImpostor) = Pairs(clips);
        output.WriteLine($"speaker halves: {halves.Count} from {halves.Select(c => c.Speaker).Distinct().Count()} speakers");
        output.WriteLine($"halves genuine : {Describe(genuine)}");
        output.WriteLine($"halves impostor: {Describe(impostor)}");
        output.WriteLine($"3 s clips genuine : {Describe(clipGenuine)}");
        output.WriteLine($"3 s clips impostor: {Describe(clipImpostor)}");

        var options = new AudioOptions();
        Assert.True(genuine.Count >= 4 && impostor.Count >= 30 && clipGenuine.Count >= 30 && clipImpostor.Count >= 100, "not enough speech to calibrate");
        // no false accept anywhere, with room below the threshold for the margin; most genuine pairs clear threshold + margin
        Assert.True(Math.Max(impostor.Max(), clipImpostor.Max()) < options.Threshold - options.Margin, $"an impostor pair scores {Math.Max(impostor.Max(), clipImpostor.Max()):0.000}");
        Assert.True(Percentile(genuine, 0.5) >= options.Threshold + options.Margin, $"median genuine half pair {Percentile(genuine, 0.5):0.000}");
        Assert.True(Percentile(clipGenuine, 0.5) >= options.Threshold + options.Margin, $"median genuine 3 s pair {Percentile(clipGenuine, 0.5):0.000}");
    }

    private static (List<double> Genuine, List<double> Impostor) Pairs(List<(string Speaker, float[] Vector)> items)
    {
        var genuine = new List<double>();
        var impostor = new List<double>();
        for (var a = 0; a < items.Count; a++)
        {
            for (var b = a + 1; b < items.Count; b++)
            {
                (items[a].Speaker == items[b].Speaker ? genuine : impostor).Add(Recognition.Cosine(items[a].Vector, items[b].Vector));
            }
        }

        return (genuine, impostor);
    }

    private static string Describe(List<double> v) => v.Count == 0
        ? "none"
        : string.Create(CultureInfo.InvariantCulture, $"n={v.Count} min={v.Min():0.000} p10={Percentile(v, 0.1):0.000} median={Percentile(v, 0.5):0.000} p90={Percentile(v, 0.9):0.000} max={v.Max():0.000}");

    /// <summary>Cuts the given spans out of a file, joins them, and asks the engine for one embedding.</summary>
    private static async Task<float[]> EmbedAsync(AudioEngineClient engine, Guid account, string input, List<(double Start, double End)> spans, string temp)
    {
        var clip = Path.Combine(temp, $"{Guid.NewGuid():N}.wav");
        static string F(double x) => x.ToString("0.###", CultureInfo.InvariantCulture);
        var cuts = string.Join(';', spans.Select((x, i) => $"[0:a]atrim=start={F(x.Start)}:end={F(x.End)},asetpts=PTS-STARTPTS[a{i}]"));
        var join = string.Concat(spans.Select((_, i) => $"[a{i}]")) + $"concat=n={spans.Count}:v=0:a=1[out]";
        await Ffmpeg(["-y", "-v", "error", "-i", input, "-filter_complex", $"{cuts};{join}", "-map", "[out]", "-ac", "1", "-ar", "16000", clip]);
        return [.. (await engine.EmbedAsync(account, clip, default)).Vector];
    }

    private static double Percentile(List<double> values, double p)
    {
        var sorted = values.Order().ToList();
        return sorted[(int)Math.Round(p * (sorted.Count - 1))];
    }

    private static async Task Ffmpeg(string[] args)
    {
        var psi = new ProcessStartInfo("ffmpeg") { RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
        foreach (var arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = Process.Start(psi)!;
        var error = await process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        Assert.True(process.ExitCode == 0, error);
    }
}
