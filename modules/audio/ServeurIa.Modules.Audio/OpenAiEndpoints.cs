using System.Globalization;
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

/// <summary>
/// OpenAI request: <c>model</c> is <c>qwen3-tts</c> (default, also for any unknown id) or <c>drama-3</c>; <c>voice</c> is a built-in id
/// (Qwen3-TTS), or <c>ref:&lt;id&gt;</c> for one of the account's reference voices.
/// </summary>
public sealed record SpeechBody(
    string? Model,
    string? Input,
    string? Voice,
    [property: JsonPropertyName("response_format")] string? ResponseFormat,
    float? Speed,
    string? Language,
    string? Instructions = null);

/// <summary>OpenAI-compatible audio routes. Failures use the OpenAI error envelope.</summary>
public static class OpenAiEndpoints
{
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
        var form = await AudioErrors.ReadFormAsync(http.Request, TranscriptionEndpoints.MaxUploadBytes, ct);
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
                language = string.IsNullOrEmpty(transcript.Language) ? LanguageDetector.Detect(transcript.Text) : transcript.Language,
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

    private static async Task Speak(SpeechBody body, HttpContext http, SpeechService speech)
    {
        var ct = http.RequestAborted;
        var format = body.ResponseFormat ?? "wav";
        if (format is not ("wav" or "pcm"))
        {
            throw new AudioException(400, $"response_format '{format}' is not supported. Use wav or pcm.");
        }

        var plan = await speech.PlanAsync(body.Model, body.Input, body.Voice, body.Language, body.Speed, body.Instructions, ct);
        if (format == "pcm")
        {
            // Raw PCM has no header: the rate goes in X-Sample-Rate, taken from the first chunk (what the engine really sent).
            http.Response.ContentType = "audio/pcm";
            await foreach (var chunk in speech.StreamAsync(plan, ct))
            {
                if (!http.Response.HasStarted)
                {
                    http.Response.Headers["X-Sample-Rate"] = (chunk.SampleRate > 0 ? chunk.SampleRate : plan.Request.SampleRate).ToString(CultureInfo.InvariantCulture);
                }

                await http.Response.Body.WriteAsync(chunk.PcmS16Le.Memory, ct);
            }

            return;
        }

        var wav = await speech.WavAsync(plan, ct);
        http.Response.ContentType = "audio/wav";
        http.Response.ContentLength = wav.Length;
        await http.Response.Body.WriteAsync(wav, ct);
    }
}
