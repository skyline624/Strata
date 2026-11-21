#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using Microsoft.AspNetCore.Authorization;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ModelContextProtocol;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Brain.Mcp;

public sealed record TranscriptionResult(
    [property: Description("Id of the stored transcription, usable with summarize.")] Guid Id,
    string Title,
    [property: Description("Detected or given language code.")] string? Language,
    double? DurationSeconds,
    [property: Description("The whole text, without speaker names.")] string Text,
    [property: Description("Speakers found. 'Name' is set when the voice matched a known person.")] IReadOnlyList<SpeakerDto> Speakers,
    [property: Description("Who said what and when (seconds). 'Speaker' is the person's name when known, else a label like SPEAKER_00.")] IReadOnlyList<TurnDto> Turns);

public sealed record SummaryResult(Guid Id, Guid TranscriptionId, string Style, string Language, string Text);

public sealed record PersonList([property: Description("People whose voices the server recognizes.")] IReadOnlyList<PersonDto> Persons);

/// <summary>Speech to text, summaries, text to speech and the people registry. Same services as <c>/api/audio</c>.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Audio)]
public sealed class AudioTools(
    TranscriptionPipeline pipeline,
    SummaryService summaries,
    SpeechService speech,
    PersonRegistry registry,
    BrainDbContext db,
    ICurrentAccount current,
    IOptions<AudioOptions> options)
{
    [McpServerTool(Name = "transcribe", Title = "Transcribe audio", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Transcribe an audio or video file into text with word timing, and tell the speakers apart (diarization). Voices that match people known to the server get their names. Give the file either as 'audio_base64' (small files; a request is capped at about 20 MB) or as 'path' of a file already on the server under an allowed media folder. The transcription is kept and has an id you can pass to summarize. Long recordings can take minutes.")]
    public Task<TranscriptionResult> Transcribe(
        [Description("The file content, base64-encoded.")] string? audio_base64 = null,
        [Description("Original file name, only used for its extension (for example meeting.mp3). Used with audio_base64.")] string? file_name = null,
        [Description("Absolute path of a file on the server, under the account's media folder or a configured media folder.")] string? path = null,
        [Description("Language code such as 'fr' or 'en'. Omit to detect it.")] string? language = null,
        [Description("Tell speakers apart. Default true.")] bool diarize = true,
        [Description("Number of speakers when you know it. Omit to detect it.")] uint? num_speakers = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var accountId = current.AccountId!.Value;
            if ((audio_base64 is null) == (path is null))
            {
                throw new McpException("Give exactly one of 'audio_base64' or 'path'.");
            }

            string mediaPath;
            if (path is not null)
            {
                mediaPath = pipeline.ResolveMediaPath(accountId, path);
            }
            else
            {
                byte[] bytes;
                try
                {
                    bytes = Convert.FromBase64String(audio_base64!);
                }
                catch (FormatException)
                {
                    throw new McpException("'audio_base64' is not valid base64.");
                }

                await using var content = new MemoryStream(bytes);
                mediaPath = await pipeline.SaveAsync(accountId, content, file_name, ct);
            }

            var title = Path.GetFileName(path ?? file_name) is { Length: > 0 } name ? name : "recording";
            var (id, task) = await pipeline.TranscribeAsync(accountId, mediaPath, title, new TranscriptionRequest(string.IsNullOrWhiteSpace(language) ? null : language, diarize, num_speakers), ct);
            if (task.State != TaskState.Succeeded)
            {
                throw new McpException($"The transcription {task.State.ToString().ToLowerInvariant()}: {task.Error ?? "no details"}.");
            }

            var t = await db.Set<Transcription>().FirstAsync(x => x.Id == id, ct);
            var names = await Views.PersonNamesAsync(db.Set<Person>(), [t], ct);
            var dto = Views.ToDto(t, names, options.Value);
            var turns = Views.DisplayTurns(t, names);
            return new TranscriptionResult(
                t.Id,
                t.Title,
                t.Language,
                t.DurationSeconds,
                Formats.ToPlainText(turns),
                dto.Speakers,
                [.. turns.Select(x => new TurnDto(x.Speaker, x.Start, x.End, x.Text))]);
        });

    [McpServerTool(Name = "summarize", Title = "Summarize a transcription", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Summarize a finished transcription with a language model hosted on this server. The summary is stored with the transcription.")]
    public Task<SummaryResult> Summarize(
        [Description("Id of a transcription, as returned by transcribe.")] Guid transcription_id,
        [Description("'structured' (title, key points, decisions, actions) or 'narrative' (flowing prose).")] string style = "structured",
        [Description("Language model id from list_models. Omit to let the server choose.")] string? model = null,
        [Description("Language of the summary, 'fr' or 'en'. Omit to follow the recording.")] string? language = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var plan = await summaries.PlanAsync(current.AccountId!.Value, transcription_id, style, model, language, ct);
            var record = await summaries.RunAsync(plan, ct);
            return new SummaryResult(record.Id, record.TranscriptionId, record.Style, record.Language, record.Text);
        });

    [McpServerTool(Name = "speak", Title = "Speak text", Destructive = false, OpenWorld = false)]
    [Description("Turn text into speech and return it as a WAV audio resource (mono, 16-bit; 24 kHz with qwen3-tts, 44.1 kHz with drama-3). Use a built-in voice id, or 'ref:<id>' for a reference voice of the account to clone it; drama-3 only clones ('ref:<id>') or uses its default voice. Up to 4096 characters.")]
    public Task<CallToolResult> Speak(
        [Description("The text to read aloud, 1 to 4096 characters.")] string text,
        [Description("Built-in voice id, or 'ref:<id>' for a cloned reference voice. Omit for the engine default.")] string? voice = null,
        [Description("Language code such as 'fr' or 'en'. Omit to let the engine decide.")] string? language = null,
        [Description("Speaking speed, 1.0 is normal (qwen3-tts only).")] float? speed = null,
        [Description("Speech model: 'qwen3-tts' (default) or 'drama-3'. Omit for the default.")] string? model = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var plan = await speech.PlanAsync(model, text, voice, language, speed, null, ct);
            var wav = await speech.WavAsync(plan, ct);
            return new CallToolResult
            {
                Content =
                [
                    new TextContentBlock { Text = $"Spoken audio, {wav.Length} bytes of WAV." },
                    AudioContentBlock.FromBytes(wav, "audio/wav"),
                ],
            };
        });

    [McpServerTool(Name = "list_persons", Title = "List known persons", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the people the server can recognize by voice, with their aliases and the voice samples kept for each.")]
    public Task<PersonList> ListPersons(CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () => new PersonList(await registry.ListAsync(ct)));
}
