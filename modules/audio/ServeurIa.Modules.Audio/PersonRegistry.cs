using System.Globalization;
using System.Text.RegularExpressions;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

/// <summary>A request the caller got wrong or cannot be honoured; becomes a ProblemDetails (or an OpenAI error).</summary>
public sealed class AudioException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>
/// People known by voice, per account. Callers rely on the account filter of <see cref="BrainDbContext"/>:
/// run it in a request, never in background code without a current account.
/// </summary>
public sealed partial class PersonRegistry(BrainDbContext db, IOptions<AudioOptions> options, TimeProvider time)
{
    private readonly AudioOptions _options = options.Value;

    public static string CleanName(string? name)
    {
        var cleaned = string.Join(' ', (name ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Normalize();
        if (cleaned.Any(char.IsControl))
        {
            throw new AudioException(400, "The name must not contain control characters.");
        }

        if (cleaned.Length is < 1 or > 100 || SpeakerLabel().IsMatch(cleaned))
        {
            throw new AudioException(400, "Give a name of 1 to 100 characters, different from SPEAKER_XX.");
        }

        return cleaned;
    }

    public static string[] CleanAliases(IEnumerable<string>? aliases, string name) =>
        [.. (aliases ?? []).Select(CleanName).Where(a => !string.Equals(a, name, StringComparison.OrdinalIgnoreCase)).Distinct(StringComparer.OrdinalIgnoreCase)];

    /// <summary>A stored vector has a model id, at most 4096 values, all finite, and is not all zeros.</summary>
    public static bool IsUsable(float[] vector, string modelId) =>
        modelId.Length != 0 && vector.Length is > 0 and <= 4096 && vector.All(float.IsFinite) && vector.Any(f => f != 0);

    public async Task<Person> GetAsync(Guid id, CancellationToken ct) =>
        await db.Set<Person>().FirstOrDefaultAsync(p => p.Id == id, ct) ?? throw new AudioException(404, "Person not found.");

    /// <summary>The person with that name or alias (case-insensitive) or a new one.</summary>
    public async Task<Person> FindOrCreateAsync(Guid accountId, string name, CancellationToken ct)
    {
        var clean = CleanName(name);
        var all = await db.Set<Person>().ToListAsync(ct);
        var found = all.FirstOrDefault(p => string.Equals(p.Name, clean, StringComparison.OrdinalIgnoreCase)
            || p.Aliases.Contains(clean, StringComparer.OrdinalIgnoreCase));
        if (found is not null)
        {
            return found;
        }

        var person = new Person { AccountId = accountId, Name = clean, CreatedAt = time.GetUtcNow() };
        db.Add(person);
        await db.SaveChangesAsync(ct);
        return person;
    }

    public async Task<Person> CreateAsync(Guid accountId, string name, IEnumerable<string>? aliases, CancellationToken ct)
    {
        var clean = CleanName(name);
        await EnsureFreeAsync(clean, null, ct);
        var person = new Person { AccountId = accountId, Name = clean, Aliases = CleanAliases(aliases, clean), CreatedAt = time.GetUtcNow() };
        db.Add(person);
        await db.SaveChangesAsync(ct);
        return person;
    }

    public async Task<Person> UpdateAsync(Person person, string name, IEnumerable<string>? aliases, CancellationToken ct)
    {
        var clean = CleanName(name);
        await EnsureFreeAsync(clean, person.Id, ct);
        person.Name = clean;
        person.Aliases = CleanAliases(aliases, clean);
        await db.SaveChangesAsync(ct);
        return person;
    }

    /// <summary>
    /// Keeps a voice sample. Needs consent, enough speech, and room: a person holds the longest
    /// <see cref="AudioOptions.MaxPrintsPerPerson"/> samples, so a sample shorter than all of them is refused.
    /// </summary>
    public async Task<VoicePrint> AddPrintAsync(Person person, float[] vector, string modelId, double speechSeconds, string source, bool consent, CancellationToken ct)
    {
        if (!consent)
        {
            throw new AudioException(400, "Consent is required to keep a voice print.");
        }

        if (speechSeconds < _options.MinSpeechSeconds)
        {
            throw new AudioException(400, string.Create(CultureInfo.InvariantCulture, $"This voice has only {speechSeconds:0.#} s of speech; at least {_options.MinSpeechSeconds:0.#} s are needed."));
        }

        if (!IsUsable(vector, modelId))
        {
            throw new AudioException(400, "The voice print is not usable.");
        }

        var now = time.GetUtcNow();
        var print = new VoicePrint
        {
            PersonId = person.Id,
            AccountId = person.AccountId,
            Vector = vector,
            ModelId = modelId,
            SpeechSeconds = speechSeconds,
            Source = source,
            ConsentAt = now,
            CreatedAt = now,
        };
        db.Add(print);

        var prints = await db.Set<VoicePrint>().Where(p => p.PersonId == person.Id).ToListAsync(ct);
        prints.Add(print);
        var surplus = prints.OrderByDescending(p => p.SpeechSeconds).ThenBy(p => p.CreatedAt).Skip(_options.MaxPrintsPerPerson).ToList();
        foreach (var drop in surplus)
        {
            if (drop == print)
            {
                db.Entry(print).State = EntityState.Detached;
            }
            else
            {
                db.Remove(drop);
            }
        }

        await db.SaveChangesAsync(ct);
        if (surplus.Contains(print))
        {
            throw new AudioException(409, $"{person.Name} already has {_options.MaxPrintsPerPerson} longer voice prints.");
        }

        return print;
    }

    /// <summary>Moves everything of <paramref name="from"/> to <paramref name="into"/> (prints trimmed to the longest, name kept as an alias) and deletes it.</summary>
    public async Task MergeAsync(Person from, Person into, CancellationToken ct)
    {
        if (from.Id == into.Id)
        {
            throw new AudioException(400, "Choose another person to merge into.");
        }

        into.Aliases = [.. into.Aliases.Concat(from.Aliases).Append(from.Name).Distinct(StringComparer.OrdinalIgnoreCase)
            .Where(a => !string.Equals(a, into.Name, StringComparison.OrdinalIgnoreCase))];

        var prints = await db.Set<VoicePrint>().Where(p => p.PersonId == from.Id || p.PersonId == into.Id).ToListAsync(ct);
        foreach (var moved in prints.Where(p => p.PersonId == from.Id))
        {
            moved.PersonId = into.Id;
        }

        foreach (var drop in prints.OrderByDescending(p => p.SpeechSeconds).ThenBy(p => p.CreatedAt).Skip(_options.MaxPrintsPerPerson))
        {
            db.Remove(drop);
        }

        await RebindSpeakersAsync(from.Id, into.Id, ct);
        db.Remove(from);
        await db.SaveChangesAsync(ct);
    }

    /// <summary>Deletes the person, all its prints, and unbinds it from every transcription of the account.</summary>
    public async Task DeleteAsync(Person person, CancellationToken ct)
    {
        await RebindSpeakersAsync(person.Id, null, ct);
        db.Remove(person); // prints cascade
        await db.SaveChangesAsync(ct);
    }

    public async Task PurgePrintsAsync(Person person, CancellationToken ct)
    {
        await db.Set<VoicePrint>().Where(p => p.PersonId == person.Id).ExecuteDeleteAsync(ct);
        foreach (var stale in db.ChangeTracker.Entries<VoicePrint>().Where(e => e.Entity.PersonId == person.Id).ToList())
        {
            stale.State = EntityState.Detached;
        }
    }

    public async Task<List<PersonDto>> ListAsync(CancellationToken ct)
    {
        var people = await db.Set<Person>().OrderBy(p => p.Name).ToListAsync(ct);
        var prints = (await db.Set<VoicePrint>().ToListAsync(ct)).ToLookup(p => p.PersonId);
        return [.. people.Select(p => ToDto(p, prints[p.Id]))];
    }

    public async Task<PersonDto> ToDtoAsync(Person person, CancellationToken ct) =>
        ToDto(person, await db.Set<VoicePrint>().Where(p => p.PersonId == person.Id).ToListAsync(ct));

    private static PersonDto ToDto(Person person, IEnumerable<VoicePrint> prints) =>
        new(person.Id, person.Name, person.Aliases, [.. prints.OrderByDescending(p => p.SpeechSeconds).Select(p => new PrintDto(p.Id, p.ModelId, p.SpeechSeconds, p.Source, p.ConsentAt, p.CreatedAt))], person.CreatedAt);

    private async Task EnsureFreeAsync(string name, Guid? except, CancellationToken ct)
    {
        var all = await db.Set<Person>().ToListAsync(ct);
        if (all.Any(p => p.Id != except && (string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase)
            || p.Aliases.Contains(name, StringComparer.OrdinalIgnoreCase))))
        {
            throw new AudioException(409, $"A person named {name} already exists.");
        }
    }

    // Speaker bindings live in the transcription rows; the account filter keeps this to the caller's own.
    private async Task RebindSpeakersAsync(Guid from, Guid? to, CancellationToken ct)
    {
        foreach (var transcription in await db.Set<Transcription>().Where(t => t.SpeakersJson.Contains(from.ToString())).ToListAsync(ct))
        {
            var speakers = Stored.Speakers(transcription);
            Stored.SetSpeakers(transcription, [.. speakers.Select(s => s.PersonId == from ? s with { PersonId = to } : s)]);
        }
    }

    [GeneratedRegex("^SPEAKER_\\d+$", RegexOptions.IgnoreCase)]
    private static partial Regex SpeakerLabel();
}
