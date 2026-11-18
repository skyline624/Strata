using System.Globalization;
using Grpc.Core;
using Microsoft.AspNetCore.Http;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Configuration;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

public sealed record ImportConsent(string? AttestedBy, DateTimeOffset? AttestedAt, string? Statement);

/// <summary><c>File</c> is the name of the multipart part holding the WAV clip; <c>Source</c> is kept on the print and makes the import idempotent.</summary>
public sealed record ImportClip(string? File, string? Source);

public sealed record ImportPerson(string? Name, string[]? Aliases, bool? CreateNew, ImportClip[]? Clips);

public sealed record ImportManifest(Guid? Account, bool? CreateNew, ImportConsent? Consent, ImportPerson[]? Persons);

/// <summary>Status: <c>new</c>, <c>exists</c> (Source already imported), <c>tooShort</c>, <c>invalid</c>, <c>embedFailed</c>, <c>overflow</c> (not among the longest prints).</summary>
public sealed record ImportClipResult(string Source, string Status, double SpeechSeconds, string? Reason);

/// <summary>Action: <c>create</c>, <c>merge</c>, <c>skip</c> (new person left without any usable clip) or <c>conflict</c> (createNew but the name is taken). Persons are identified by their position in the manifest, never by name.</summary>
public sealed record ImportPersonResult(int Index, string Action, Guid? PersonId, int AliasesAdded, int AliasesSkipped, int PrintsEvicted, IReadOnlyList<ImportClipResult> Clips);

public sealed record ImportReport(
    bool Applied,
    Guid Account,
    int PersonsCreated,
    int PersonsMerged,
    int PrintsAdded,
    int PrintsRejected,
    int PrintsExisting,
    int PrintsEvicted,
    IReadOnlyList<ImportPersonResult> Persons);

public sealed record RollbackReport(int PrintsDeleted, int PersonsDeleted);

public sealed record ValidationRow(string ModelId, int VectorLength, int Persons, int Tested, int Correct, int WrongPerson, int Unrecognised, double Accuracy, double SameMin, double SameMedian, double OtherMax);

public sealed record ValidationReport(Guid Account, double Threshold, double Margin, IReadOnlyList<ValidationRow> Models);

public sealed record LooPrint(Guid PersonId, string ModelId, float[] Vector);

/// <summary>Admin import of voice prints recomputed from audio clips, for an account named explicitly (never the caller's by default).</summary>
public sealed class VoiceImportService(
    BrainDbContext db,
    AudioEngineClient engine,
    IOptions<AudioOptions> options,
    IOptions<BrainOptions> brain,
    ICurrentAccount current,
    TimeProvider time)
{
    public const int MaxPersons = 200;
    public const int MaxClipsPerPerson = 20;
    public const long MaxClipBytes = 20L << 20;
    public const int MinStatementLength = 20;

    private readonly AudioOptions _options = options.Value;

    private sealed class Clip(string source)
    {
        public string Source { get; } = source;

        public string Status { get; set; } = "new";

        public string? Reason { get; set; }

        public double Seconds { get; set; }

        public string? Path { get; set; }

        public float[] Vector { get; set; } = [];

        public string ModelId { get; set; } = "";

        public ImportClipResult ToResult() => new(Source, Status, Seconds, Reason);
    }

    private sealed class Slot(Person person, bool isNew, List<VoicePrint> existing)
    {
        public Person Person { get; } = person;

        public bool IsNew { get; } = isNew;

        public List<VoicePrint> Existing { get; } = existing;

        public int Index { get; set; }

        public string Action { get; set; } = "";

        public int AliasesAdded { get; set; }

        public int AliasesSkipped { get; set; }

        public List<Clip> Clips { get; } = [];

        public int Evicted { get; set; }
    }

    private sealed record Rank(double Seconds, bool IsNew, VoicePrint? Old, Clip? Clip);

    public async Task<ImportReport> ImportAsync(ImportManifest manifest, IFormFileCollection files, bool apply, CancellationToken ct)
    {
        var accountId = manifest.Account is { } a && a != Guid.Empty
            ? a
            : throw new AudioException(400, "'account' is required: name the account that receives the voice prints.");
        if (!await db.Accounts.AnyAsync(x => x.Id == accountId, ct))
        {
            throw new AudioException(404, "Target account not found.");
        }

        var (attestedAt, audit) = ValidateConsent(manifest.Consent);
        var requested = manifest.Persons ?? [];
        if (requested.Length is 0 or > MaxPersons)
        {
            throw new AudioException(400, $"List 1 to {MaxPersons} persons.");
        }

        var names = requested.Select(p => PersonRegistry.CleanName(p.Name)).ToArray();
        if (names.Distinct(StringComparer.OrdinalIgnoreCase).Count() != names.Length)
        {
            throw new AudioException(400, "Each person must appear once in the manifest.");
        }

        var people = await Scoped<Person>(accountId, apply).ToListAsync(ct);
        var prints = (await Scoped<VoicePrint>(accountId, apply).ToListAsync(ct)).ToLookup(p => p.PersonId);
        var knownSources = prints.SelectMany(g => g).Select(p => p.Source).ToHashSet(StringComparer.Ordinal);
        var slots = people.Select(p => new Slot(p, false, [.. prints[p.Id]])).ToList();
        var seenSources = new HashSet<string>(StringComparer.Ordinal);
        var directory = Path.Combine(brain.Value.DataDir, "voiceimport", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        var now = time.GetUtcNow();
        var touched = new List<Slot>();

        try
        {
            for (var i = 0; i < requested.Length; i++)
            {
                var name = names[i];
                var slot = slots.FirstOrDefault(s => Matches(s.Person, name));
                var createNew = requested[i].CreateNew ?? manifest.CreateNew ?? false;
                if (slot is null)
                {
                    slot = new Slot(new Person { AccountId = accountId, Name = name, CreatedAt = now }, true, []);
                    slots.Add(slot);
                    slot.Action = "create";
                }
                else if (createNew || touched.Contains(slot))
                {
                    touched.Add(new Slot(slot.Person, false, []) { Index = i, Action = "conflict" });
                    continue;
                }
                else
                {
                    slot.Action = slot.IsNew ? "create" : "merge";
                }

                slot.Index = i;
                touched.Add(slot);
                AddAliases(slot, PersonRegistry.CleanAliases(requested[i].Aliases, name), slots);

                var clips = requested[i].Clips ?? [];
                if (clips.Length > MaxClipsPerPerson)
                {
                    throw new AudioException(400, $"At most {MaxClipsPerPerson} clips per person.");
                }

                foreach (var spec in clips)
                {
                    slot.Clips.Add(await StageClipAsync(spec, files, directory, knownSources, seenSources, ct));
                }
            }

            if (apply)
            {
                await EmbedAsync(touched.SelectMany(s => s.Clips), ct);
            }

            return await FinishAsync(accountId, apply, attestedAt, audit, touched, now, ct);
        }
        finally
        {
            try
            {
                Directory.Delete(directory, true);
            }
            catch (IOException)
            {
                // best effort: the folder only holds copies of the uploaded clips
            }
        }
    }

    /// <summary>Deletes the prints of the account whose Source starts with the prefix (rollback of an import).</summary>
    public async Task<RollbackReport> RollbackAsync(Guid? account, string? sourcePrefix, bool deleteEmptyPersons, CancellationToken ct)
    {
        if (account is not { } accountId || accountId == Guid.Empty)
        {
            throw new AudioException(400, "'account' is required.");
        }

        if (sourcePrefix is not { Length: >= 3 } prefix)
        {
            throw new AudioException(400, "'sourcePrefix' is required (3 characters at least).");
        }

        var doomed = await Scoped<VoicePrint>(accountId, true).Where(p => p.Source.StartsWith(prefix)).ToListAsync(ct);
        db.RemoveRange(doomed);
        var personIds = doomed.Select(p => p.PersonId).Distinct().ToList();
        await db.SaveChangesAsync(ct);

        var removedPersons = 0;
        if (deleteEmptyPersons)
        {
            foreach (var id in personIds)
            {
                var empty = !await db.Set<VoicePrint>().IgnoreQueryFilters().AnyAsync(p => p.PersonId == id, ct);
                var bound = await db.Set<Transcription>().IgnoreQueryFilters().AnyAsync(t => t.AccountId == accountId && t.SpeakersJson.Contains(id.ToString()), ct);
                if (empty && !bound && await Scoped<Person>(accountId, true).FirstOrDefaultAsync(p => p.Id == id, ct) is { } person)
                {
                    db.Remove(person);
                    removedPersons++;
                }
            }
        }

        db.Audit(time, current.AccountId, "voiceimport.rollback", string.Create(CultureInfo.InvariantCulture, $"account={accountId} prefix={prefix} prints={doomed.Count} persons={removedPersons}"));
        await db.SaveChangesAsync(ct);
        return new RollbackReport(doomed.Count, removedPersons);
    }

    /// <summary>Leave-one-out over the stored prints of an account: each print is taken out and recognised against the rest.</summary>
    public async Task<ValidationReport> ValidateAsync(Guid? account, double? threshold, double? margin, CancellationToken ct)
    {
        if (account is not { } accountId || accountId == Guid.Empty)
        {
            throw new AudioException(400, "'account' is required.");
        }

        var prints = await Scoped<VoicePrint>(accountId, false).ToListAsync(ct);
        var effective = new AudioOptions
        {
            Threshold = threshold ?? _options.Threshold,
            PyannoteThreshold = threshold ?? _options.PyannoteThreshold,
            Margin = margin ?? _options.Margin,
            MinSpeechSeconds = 0,
        };
        var rows = LeaveOneOut([.. prints.Select(p => new LooPrint(p.PersonId, p.ModelId, p.Vector))], effective);
        return new ValidationReport(accountId, effective.Threshold, effective.Margin, rows);
    }

    /// <summary>Pure: for every model, the prints of persons holding at least two prints of it, each tested against all the others.</summary>
    public static IReadOnlyList<ValidationRow> LeaveOneOut(IReadOnlyList<LooPrint> prints, AudioOptions options)
    {
        var rows = new List<ValidationRow>();
        foreach (var model in prints.GroupBy(p => p.ModelId).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var all = model.ToList();
            var eligible = all.GroupBy(p => p.PersonId).Where(g => g.Count() >= 2).SelectMany(g => g).ToList();
            int correct = 0, wrong = 0, unrecognised = 0;
            var same = new List<double>();
            var other = new List<double>();
            foreach (var held in eligible)
            {
                var rest = all.Where(p => !ReferenceEquals(p, held)).ToList();
                var known = rest.GroupBy(p => p.PersonId).Select(g => new KnownPerson(g.Key, [.. g.Select(p => new KnownPrint(p.ModelId, p.Vector))])).ToList();
                var match = Recognition.Recognize([new SpeakerVoice("held", held.ModelId, held.Vector, double.MaxValue)], known, options);
                if (match.Count == 0)
                {
                    unrecognised++;
                }
                else if (match[0].PersonId == held.PersonId)
                {
                    correct++;
                }
                else
                {
                    wrong++;
                }

                same.Add(rest.Where(p => p.PersonId == held.PersonId).Max(p => Recognition.Cosine(held.Vector, p.Vector)));
                var others = rest.Where(p => p.PersonId != held.PersonId).Select(p => Recognition.Cosine(held.Vector, p.Vector)).ToList();
                if (others.Count > 0)
                {
                    other.Add(others.Max());
                }
            }

            rows.Add(new ValidationRow(
                model.Key,
                all[0].Vector.Length,
                eligible.Select(p => p.PersonId).Distinct().Count(),
                eligible.Count,
                correct,
                wrong,
                unrecognised,
                eligible.Count == 0 ? 0 : Math.Round((double)correct / eligible.Count, 4),
                same.Count == 0 ? 0 : Math.Round(same.Min(), 4),
                same.Count == 0 ? 0 : Math.Round(Median(same), 4),
                other.Count == 0 ? 0 : Math.Round(other.Max(), 4)));
        }

        return rows;
    }

    private static double Median(List<double> values)
    {
        values.Sort();
        return values.Count % 2 == 1 ? values[values.Count / 2] : (values[(values.Count / 2) - 1] + values[values.Count / 2]) / 2;
    }

    // Rows of one account regardless of the caller's own account (the global filter is for the caller).
    private IQueryable<T> Scoped<T>(Guid accountId, bool tracked)
        where T : class, IAccountOwned
    {
        var query = db.Set<T>().IgnoreQueryFilters().Where(e => e.AccountId == accountId);
        return tracked ? query : query.AsNoTracking();
    }

    private static bool Matches(Person person, string name) =>
        string.Equals(person.Name, name, StringComparison.OrdinalIgnoreCase) || person.Aliases.Contains(name, StringComparer.OrdinalIgnoreCase);

    private (DateTimeOffset At, string Audit) ValidateConsent(ImportConsent? consent)
    {
        if (consent is not { AttestedBy: { } by, AttestedAt: { } at, Statement: { } statement })
        {
            throw new AudioException(400, "'consent' is required: attestedBy, attestedAt and statement.");
        }

        by = by.Trim();
        statement = statement.Trim();
        if (by.Length is 0 or > 100 || statement.Length < MinStatementLength || statement.Length > 2000 || at > time.GetUtcNow().AddMinutes(5) || by.Any(char.IsControl))
        {
            throw new AudioException(400, $"Consent: attestedBy (1 to 100 characters), attestedAt (not in the future) and a statement of {MinStatementLength} to 2000 characters are needed.");
        }

        return (at, $"by={by} at={at:O} statement={(statement.Length > 400 ? statement[..400] : statement)}");
    }

    private static void AddAliases(Slot slot, string[] aliases, List<Slot> slots)
    {
        foreach (var alias in aliases.Where(a => !Matches(slot.Person, a)))
        {
            if (slots.Any(s => s != slot && Matches(s.Person, alias)))
            {
                slot.AliasesSkipped++;
            }
            else
            {
                slot.Person.Aliases = [.. slot.Person.Aliases, alias];
                slot.AliasesAdded++;
            }
        }
    }

    private async Task<Clip> StageClipAsync(ImportClip spec, IFormFileCollection files, string directory, HashSet<string> knownSources, HashSet<string> seenSources, CancellationToken ct)
    {
        var source = spec.Source?.Trim() ?? "";
        if (source.Length is 0 or > 200 || !source.Contains(':') || source.Any(char.IsControl))
        {
            return new Clip("(invalid)") { Status = "invalid", Reason = "source must be 1 to 200 characters, contain ':' and no control character" };
        }

        var clip = new Clip(source);
        if (!seenSources.Add(source))
        {
            clip.Status = "invalid";
            clip.Reason = "source listed twice in the manifest";
        }
        else if (knownSources.Contains(source))
        {
            clip.Status = "exists";
        }
        else if (spec.File is not { Length: > 0 } part || files.GetFile(part) is not { Length: > 0 and <= MaxClipBytes } file)
        {
            clip.Status = "invalid";
            clip.Reason = $"audio part missing, empty or larger than {MaxClipBytes >> 20} MB";
        }
        else
        {
            clip.Path = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".wav");
            await using (var target = File.Create(clip.Path))
            {
                await file.CopyToAsync(target, ct);
            }

            if (Wav.Duration(clip.Path) is not { } seconds)
            {
                clip.Status = "invalid";
                clip.Reason = "not a readable WAV file";
            }
            else if ((clip.Seconds = seconds) < _options.MinSpeechSeconds)
            {
                clip.Status = "tooShort";
                clip.Reason = string.Create(CultureInfo.InvariantCulture, $"{seconds:0.#} s of speech, {_options.MinSpeechSeconds:0.#} s needed");
            }
        }

        return clip;
    }

    private async Task EmbedAsync(IEnumerable<Clip> clips, CancellationToken ct)
    {
        foreach (var clip in clips.Where(c => c.Status == "new"))
        {
            try
            {
                var reply = await engine.EmbedAsync(current.AccountId!.Value, clip.Path!, ct);
                clip.Vector = [.. reply.Vector];
                clip.ModelId = reply.ModelId;
                if (!PersonRegistry.IsUsable(clip.Vector, clip.ModelId))
                {
                    clip.Status = "embedFailed";
                    clip.Reason = "the engine returned an unusable vector";
                }
            }
            catch (RpcException ex) when (ex.StatusCode == StatusCode.InvalidArgument)
            {
                clip.Status = "embedFailed";
                clip.Reason = "the engine refused the audio";
            }
        }
    }

    // Keeps the longest MaxPrintsPerPerson prints of each person (existing ones win ties), then stores or only reports.
    private async Task<ImportReport> FinishAsync(Guid accountId, bool apply, DateTimeOffset attestedAt, string audit, List<Slot> touched, DateTimeOffset now, CancellationToken ct)
    {
        var results = new List<ImportPersonResult>();
        int created = 0, merged = 0, added = 0, rejected = 0, existing = 0, evicted = 0;
        foreach (var slot in touched)
        {
            if (slot.Action == "conflict")
            {
                results.Add(new ImportPersonResult(slot.Index, "conflict", null, 0, 0, 0, []));
                continue;
            }

            var candidates = slot.Clips.Where(c => c.Status == "new").ToList();
            var kept = slot.Existing.Select(p => new Rank(p.SpeechSeconds, false, p, null))
                .Concat(candidates.Select(c => new Rank(c.Seconds, true, null, c)))
                .OrderByDescending(r => r.Seconds).ThenBy(r => r.IsNew)
                .Take(_options.MaxPrintsPerPerson).ToList();
            foreach (var clip in candidates.Where(c => !kept.Any(r => r.Clip == c)))
            {
                clip.Status = "overflow";
                clip.Reason = $"{_options.MaxPrintsPerPerson} longer prints already kept";
            }

            if (slot.IsNew && kept.Count == 0)
            {
                // a person without any usable voice print is not worth creating
                slot.Action = "skip";
            }

            var dropped = slot.Existing.Where(p => !kept.Any(r => r.Old == p)).ToList();
            slot.Evicted = dropped.Count;
            if (apply && slot.Action != "skip")
            {
                if (slot.IsNew)
                {
                    db.Add(slot.Person);
                }

                db.RemoveRange(dropped);
                foreach (var clip in kept.Where(r => r.IsNew).Select(r => r.Clip!))
                {
                    db.Add(new VoicePrint
                    {
                        PersonId = slot.Person.Id,
                        AccountId = accountId,
                        Vector = clip.Vector,
                        ModelId = clip.ModelId,
                        SpeechSeconds = clip.Seconds,
                        Source = clip.Source,
                        ConsentAt = attestedAt,
                        CreatedAt = now,
                    });
                }
            }

            created += slot.Action == "create" ? 1 : 0;
            merged += slot.Action == "merge" ? 1 : 0;
            added += kept.Count(r => r.IsNew);
            existing += slot.Clips.Count(c => c.Status == "exists");
            rejected += slot.Clips.Count(c => c.Status is "invalid" or "tooShort" or "embedFailed" or "overflow");
            evicted += dropped.Count;
            results.Add(new ImportPersonResult(slot.Index, slot.Action, apply && slot.Action != "skip" ? slot.Person.Id : null, slot.AliasesAdded, slot.AliasesSkipped, slot.Evicted, [.. slot.Clips.Select(c => c.ToResult())]));
        }

        if (apply)
        {
            db.Audit(time, current.AccountId, "voiceimport.apply", string.Create(CultureInfo.InvariantCulture, $"account={accountId} persons={created}+{merged} prints={added} {audit}"));
            await db.SaveChangesAsync(ct);
        }

        return new ImportReport(apply, accountId, created, merged, added, rejected, existing, evicted, results);
    }
}
