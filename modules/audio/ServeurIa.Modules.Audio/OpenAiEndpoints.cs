using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

/// <summary>OpenAI request: <c>voice</c> is a built-in id, or <c>ref:&lt;id&gt;</c> for one of the account's reference voices.</summary>
public sealed record SpeechBody(
    string? Model,
    string? Input,
    string? Voice,
    [property: JsonPropertyName("response_format")] string? ResponseFormat,
    float? Speed,
    string? Language);

/// <summary>OpenAI-compatible audio routes. Failures use the OpenAI error envelope.</summary>
public static class OpenAiEndpoints
{
    private const int MaxInputChars = 4096;

    public static void MapOpenAiAudioEndpoints(this IEndpointRouteBuilder app)
    {
        var group = app.MapGroup("/v1/audio")
            .WithTags("Audio")
            .RequireAuthorization(Scopes.Policy(Scopes.Audio))
            .WithAudioErrors(openAi: true);

        group.MapPost("/transcriptions", Transcribe);
        group.MapPost("/speech", Speak);
    }

    private static async Task<IResult> Transcribe(HttpContext http, ICurrentAccount current, TranscriptionPipeline pipeline, AudioEngineClient engine, CancellationToken ct)
    {
        AudioErrors.AllowBody(http.Request, TranscriptionEndpoints.MaxUploadBytes);
        if (!http.Request.HasFormContentType)
        {
            throw new AudioException(400, "Send the audio as multipart/form-data with a 'file' part.");
        }

        var form = await http.Request.ReadFormAsync(ct);
        if (form.Files.GetFile("file") is not { Length: > 0 } file)
        {
            throw new AudioException(400, "The 'file' part is missing or empty.");
        }

        var format = form["response_format"].ToString() is { Length: > 0 } f ? f : "json";
        if (format is not ("json" or "text" or "srt" or "vtt" or "verbose_json"))
        {
            throw new AudioException(400, $"response_format '{format}' is not supported. Use json, text, srt, vtt or verbose_json.");
        }

        var granularities = form["timestamp_granularities[]"].Concat(form["timestamp_granularities"]).ToList();
        var accountId = current.AccountId!.Value;
        string path;
        await using (var content = file.OpenReadStream())
        {
            path = await pipeline.SaveAsync(accountId, content, file.FileName, ct);
        }

        try
        {
            var language = form["language"].ToString();
            var analysis = await engine.AnalyzeAsync(accountId, pipeline.PriorityFor(path), path, language.Length > 0 ? language : null, false, null, null, ct);
            return Render(analysis.Transcript, format, granularities.Contains("word"), granularities.Contains("segment") || granularities.Count == 0);
        }
        finally
        {
            TranscriptionEndpoints.TryDelete(path);
        }
    }

    private static IResult Render(Transcript transcript, string format, bool words, bool segments)
    {
        var turns = transcript.Segments.Count > 0
            ? transcript.Segments.Select(s => new Turn(null, s.Start, s.End, s.Text.Trim(), [])).ToList()
            : [new Turn(null, 0, transcript.DurationSeconds, transcript.Text, [])];
        return format switch
        {
            "text" => Results.Text(transcript.Text, "text/plain", Encoding.UTF8),
            "srt" => Results.Text(Formats.ToSrt(turns), "application/x-subrip", Encoding.UTF8),
            "vtt" => Results.Text(Formats.ToVtt(turns), "text/vtt", Encoding.UTF8),
            "verbose_json" => Results.Json(new
            {
                task = "transcribe",
                language = transcript.Language,
                duration = transcript.DurationSeconds,
                text = transcript.Text,
                segments = segments
                    ? turns.Select((t, i) => new { id = i, seek = 0, start = t.Start, end = t.End, text = t.Text, tokens = Array.Empty<int>(), temperature = 0.0, avg_logprob = 0.0, compression_ratio = 0.0, no_speech_prob = 0.0 })
                    : null,
                words = words ? transcript.Words.Select(w => new { word = w.Text, start = w.Start, end = w.End }) : null,
            }, new JsonSerializerOptions { DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull }),
            _ => Results.Json(new { text = transcript.Text }),
        };
    }

    private static async Task Speak(SpeechBody body, HttpContext http, ICurrentAccount current, BrainDbContext db, AudioEngineClient engine)
    {
        var ct = http.RequestAborted;
        if (string.IsNullOrWhiteSpace(body.Input) || body.Input.Length > MaxInputChars)
        {
            throw new AudioException(400, $"'input' must hold 1 to {MaxInputChars} characters.");
        }

        var format = body.ResponseFormat ?? "wav";
        if (format is not ("wav" or "pcm"))
        {
            throw new AudioException(400, $"response_format '{format}' is not supported. Use wav or pcm.");
        }

        var request = new SynthesizeRequest { Text = body.Input, Speed = body.Speed ?? 1f, Language = body.Language ?? "", SampleRate = 24000 };
        var voice = body.Voice ?? "";
        if (voice.StartsWith("ref:", StringComparison.Ordinal))
        {
            if (!Guid.TryParse(voice.AsSpan(4), out var id) || await db.Set<ReferenceVoice>().FirstOrDefaultAsync(v => v.Id == id, ct) is not { } reference)
            {
                throw new AudioException(404, "Reference voice not found.");
            }

            request.ReferenceAudio = new AudioInput { Path = reference.FilePath };
            request.ReferenceText = reference.Text;
            if (request.Language.Length == 0)
            {
                request.Language = reference.Language;
            }
        }
        else
        {
            request.Voice = voice;
        }

        var chunks = engine.SynthesizeAsync(current.AccountId!.Value, request, ct);
        if (format == "pcm")
        {
            http.Response.ContentType = "audio/pcm";
            await foreach (var chunk in chunks)
            {
                await http.Response.Body.WriteAsync(chunk.PcmS16Le.Memory, ct);
            }

            return;
        }

        // A WAV header carries the length, so the audio is complete before the first byte goes out.
        using var pcm = new MemoryStream();
        var sampleRate = 24000;
        await foreach (var chunk in chunks)
        {
            sampleRate = chunk.SampleRate > 0 ? (int)chunk.SampleRate : sampleRate;
            chunk.PcmS16Le.WriteTo(pcm);
        }

        http.Response.ContentType = "audio/wav";
        http.Response.ContentLength = 44 + pcm.Length;
        await http.Response.Body.WriteAsync(Wav.Header((int)pcm.Length, sampleRate), ct);
        await http.Response.Body.WriteAsync(pcm.GetBuffer().AsMemory(0, (int)pcm.Length), ct);
    }
}
