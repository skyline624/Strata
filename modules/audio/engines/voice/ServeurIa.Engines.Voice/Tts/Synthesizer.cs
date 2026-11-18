using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Engines.Voice.Audio;

namespace ServeurIa.Engines.Voice.Tts;

public sealed record SynthesisRequest(string Text, string Voice, string Language, float Speed, float[]? Reference, string ReferenceText, int SampleRate);
public sealed record SynthesizedAudio(float[] Samples, int SampleRate, bool Final);
public sealed record VoiceInfo(string Id, string Language, string Model, bool Cloning);

/// <summary>Runs one warm Qwen3-TTS ONNX worker at a time, on the card assigned to this engine.</summary>
public sealed class Synthesizer(IOptions<VoiceOptions> options, OnnxRuntimeSelector onnx, ILogger<Synthesizer> logger) : IDisposable
{
    public const int NativeRate = 24000;
    public const string PresetModel = "qwen3-tts-1.7b-customvoice";
    public const string CloneModel = "qwen3-tts-1.7b-base";
    private const int MaxReferenceSeconds = 20;
    private const string DefaultVoice = "vivian";
    private static readonly string[] Presets = [DefaultVoice, "ryan", "aiden", "serena", "eric", "dylan", "uncle_fu", "ono_anna", "sohee"];
    private static readonly Dictionary<string, string> Languages = new(StringComparer.OrdinalIgnoreCase)
    {
        ["en"] = "english", ["fr"] = "french", ["de"] = "german", ["it"] = "italian",
        ["es"] = "spanish", ["pt"] = "portuguese", ["ru"] = "russian", ["zh"] = "chinese",
        ["ja"] = "japanese", ["ko"] = "korean",
    };

    private readonly SemaphoreSlim _workerGate = new(1);
    private Process? _worker;
    private string? _model;

    public async IAsyncEnumerable<SynthesizedAudio> Synthesize(
        SynthesisRequest request, [EnumeratorCancellation] CancellationToken ct)
    {
        var sentences = TtsText.Prepare(request.Text);
        if (sentences.Count == 0)
        {
            throw new ArgumentException("text is empty");
        }

        var speed = request.Speed == 0 ? 1f : request.Speed;
        if (!float.IsFinite(speed) || speed is < 0.25f or > 4f)
        {
            throw new ArgumentException("speed must be between 0.25 and 4");
        }

        var rate = request.SampleRate == 0 ? NativeRate : request.SampleRate;
        if (rate is < 8000 or > 48000)
        {
            throw new ArgumentException("sample_rate must be between 8000 and 48000");
        }

        var clone = request.Reference is not null;
        var language = ResolveLanguage(request.Language, clone ? "" : request.Voice);
        var voice = clone ? null : ResolveVoice(request.Voice);
        string? reference = null;
        if (request.Reference is { } samples)
        {
            if (samples.Length == 0 || samples.Length > MaxReferenceSeconds * NativeRate)
            {
                throw new ArgumentException("reference audio must contain up to 20 seconds");
            }

            if (string.IsNullOrWhiteSpace(request.ReferenceText) || request.ReferenceText.Length > 4096)
            {
                throw new ArgumentException("reference_text must contain 1 to 4096 characters");
            }

            reference = Convert.ToBase64String(Pcm.ToS16le(samples));
        }

        await _workerGate.WaitAsync(ct);
        try
        {
            await StartAsync(clone ? CloneModel : PresetModel, ct);
            for (var i = 0; i < sentences.Count; i++)
            {
                var command = JsonSerializer.Serialize(new { text = sentences[i], voice, language, speed, reference, referenceText = request.ReferenceText });
                var pcm = await SynthesizeAsync(command, ct);
                yield return new SynthesizedAudio(Pcm.Resample(pcm, NativeRate, rate), rate, i == sentences.Count - 1);
            }
        }
        finally
        {
            _workerGate.Release();
        }
    }

    public static IReadOnlyList<VoiceInfo> ListVoices() =>
    [
        .. Presets.Select(id => new VoiceInfo(id, "auto", PresetModel, Cloning: false)),
        new VoiceInfo("qwen3-clone", "auto", CloneModel, Cloning: true),
    ];

    internal static string ResolveLanguage(string language, string voice)
    {
        if (language.Length == 0)
        {
            language = LegacyLanguage(voice.ToLowerInvariant()) ?? "auto";
        }

        if (language.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return "auto";
        }

        var code = language.Split('-')[0];
        return Languages.TryGetValue(code, out var name) ? name
            : Languages.Values.FirstOrDefault(value => value.Equals(language, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"unsupported Qwen3-TTS language '{language}'");
    }

    internal static string ResolveVoice(string voice)
    {
        var preset = Presets.FirstOrDefault(id => id.Equals(voice, StringComparison.OrdinalIgnoreCase));
        return preset ?? (voice.Length == 0 || LegacyLanguage(voice.ToLowerInvariant()) is not null
            ? DefaultVoice
            : throw new ArgumentException($"unknown Qwen3-TTS voice '{voice}'"));
    }

    // Existing Kokoro ids retain their language and use the new default voice.
    private static string? LegacyLanguage(string voice) =>
        voice.Length > 3 && voice[2] == '_' && voice[1] is 'f' or 'm'
            ? voice[0] switch { 'a' or 'b' => "en", 'e' => "es", 'f' => "fr", 'h' => "auto", 'i' => "it", 'j' => "ja", 'p' => "pt", 'z' => "zh", _ => null }
            : null;

    private async Task StartAsync(string model, CancellationToken ct)
    {
        if (_model == model && _worker is { HasExited: false })
        {
            return;
        }

        Dispose();
        var root = options.Value;
        if (!File.Exists(root.Path($"{model}/cuda_fp16/talker_cache.onnx")) ||
            !File.Exists(root.Path($"{model}-tokenizer/config.json")))
        {
            throw new NotSupportedException($"Qwen3-TTS model is missing: {model}");
        }

        var start = new ProcessStartInfo(root.PythonPath)
        {
            UseShellExecute = false,
            RedirectStandardError = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = Encoding.UTF8,
            CreateNoWindow = true,
        };
        foreach (var argument in new[] { "-u", Path.Combine(AppContext.BaseDirectory, "Tts", "qwen_worker.py"),
                     Path.GetFullPath(root.ModelsDir), model, onnx.Name, root.NumThreads.ToString(CultureInfo.InvariantCulture), root.FfmpegPath })
        {
            start.ArgumentList.Add(argument);
        }

        var process = new Process { StartInfo = start };
        process.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is { Length: > 0 } line)
            {
                logger.LogInformation("Qwen3-TTS: {Line}", line);
            }
        };
        try
        {
            process.Start();
            _worker = process;
            process.BeginErrorReadLine();
            using var response = await ReadReplyAsync(ct);
            if (!response.RootElement.TryGetProperty("ready", out var ready) || !ready.GetBoolean())
            {
                throw new InvalidOperationException("Qwen3-TTS worker did not initialize");
            }

            _model = model;
        }
        catch (Win32Exception ex)
        {
            process.Dispose();
            throw new NotSupportedException("Qwen3-TTS Python runtime is unavailable", ex);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private async Task<float[]> SynthesizeAsync(string command, CancellationToken ct)
    {
        try
        {
            await _worker!.StandardInput.WriteLineAsync(command.AsMemory(), ct);
            await _worker.StandardInput.FlushAsync(ct);
            using var reply = await ReadReplyAsync(ct);
            if (reply.RootElement.TryGetProperty("error", out var error))
            {
                throw new InvalidOperationException(error.GetString());
            }

            return Pcm.FromS16le(reply.RootElement.GetProperty("pcm").GetBytesFromBase64());
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private async Task<JsonDocument> ReadReplyAsync(CancellationToken ct)
    {
        var reply = await _worker!.StandardOutput.ReadLineAsync(ct);
        return reply is not null ? JsonDocument.Parse(reply)
            : throw new InvalidOperationException($"Qwen3-TTS worker exited with code {_worker.ExitCode}");
    }

    public void Dispose()
    {
        if (_worker is { } process)
        {
            _worker = null;
            _model = null;
            try
            {
                process.Kill(entireProcessTree: true);
                process.WaitForExit();
            }
            catch (InvalidOperationException) when (process.HasExited)
            {
            }
            finally
            {
                process.Dispose();
            }
        }
    }
}
