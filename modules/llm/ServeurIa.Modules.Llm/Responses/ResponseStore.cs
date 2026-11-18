using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.Responses;

/// <summary>Stored responses of the current account (the entity's account filter does the isolation), with their retention.</summary>
public static class ResponseStore
{
    public const string RetentionKey = "llm.responses.retentionDays";
    public const int DefaultRetentionDays = 30;

    private static readonly TimeSpan PurgeEvery = TimeSpan.FromHours(1);
    private static long _lastPurge;

    public static async Task<int> RetentionDaysAsync(ISettingsStore settings, CancellationToken ct) =>
        await settings.GetAsync<int?>(RetentionKey, ct) ?? DefaultRetentionDays;

    /// <summary>A live (not expired) response of the current account, or null.</summary>
    public static Task<StoredResponse?> FindAsync(BrainDbContext db, string id, TimeProvider time, CancellationToken ct)
    {
        var now = time.GetUtcNow();
        return db.Set<StoredResponse>().FirstOrDefaultAsync(r => r.Id == id && r.ExpiresAt > now, ct);
    }

    /// <summary>The items of the conversation up to <paramref name="id"/>, for <c>previous_response_id</c>.</summary>
    public static async Task<IReadOnlyList<JsonElement>> HistoryAsync(BrainDbContext db, string id, TimeProvider time, CancellationToken ct)
    {
        var stored = await FindAsync(db, id, time, ct)
            ?? throw new LlmApiException(StatusCodes.Status400BadRequest, $"Previous response with id '{id}' not found.", "previous_response_not_found", "previous_response_id");
        using var document = JsonDocument.Parse(stored.ItemsJson);
        return [.. document.RootElement.EnumerateArray().Select(i => i.Clone())];
    }

    /// <summary>Keeps the finished <paramref name="run"/> (no-op when retention is 0). Expired responses of every account are purged now and then.</summary>
    public static async Task SaveAsync(
        BrainDbContext db,
        ISettingsStore settings,
        TimeProvider time,
        Guid accountId,
        ResponseRun run,
        IReadOnlyList<JsonElement> input,
        CancellationToken ct)
    {
        var days = await RetentionDaysAsync(settings, ct);
        if (days <= 0 || run.Final is null)
        {
            return;
        }

        var now = time.GetUtcNow();
        await PurgeAsync(db, now, ct);
        var items = new JsonArray([.. input.Select(i => JsonNode.Parse(i.GetRawText())), .. run.OutputItems]);
        db.Add(new StoredResponse
        {
            Id = run.Id,
            AccountId = accountId,
            Model = run.Model,
            Status = (string)run.Final["status"]!,
            ResponseJson = run.Final.ToJsonString(),
            ItemsJson = items.ToJsonString(),
            CreatedAt = now,
            ExpiresAt = now.AddDays(days),
        });
        await db.SaveChangesAsync(ct);
    }

    private static async Task PurgeAsync(BrainDbContext db, DateTimeOffset now, CancellationToken ct)
    {
        var last = Interlocked.Read(ref _lastPurge);
        if (now.UtcTicks - last < PurgeEvery.Ticks || Interlocked.CompareExchange(ref _lastPurge, now.UtcTicks, last) != last)
        {
            return;
        }

        await db.Set<StoredResponse>().IgnoreQueryFilters().Where(r => r.ExpiresAt <= now).ExecuteDeleteAsync(ct);
    }
}

/// <summary>The responses being generated right now, so that one can be told apart (<c>GET</c>) or cancelled (<c>POST .../cancel</c>) from another connection.</summary>
public sealed class ResponseRegistry
{
    private readonly ConcurrentDictionary<string, Running> _running = new();

    /// <summary>A run in progress; disposing it forgets it. <see cref="Token"/> is cancelled by <see cref="Running.Cancel"/> or by <c>ct</c>.</summary>
    public sealed class Running(ResponseRegistry owner, ResponseRun run, Guid accountId, CancellationToken ct) : IDisposable
    {
        private readonly CancellationTokenSource _cts = CancellationTokenSource.CreateLinkedTokenSource(ct);

        public ResponseRun Run { get; } = run;

        public Guid AccountId { get; } = accountId;

        public CancellationToken Token => _cts.Token;

        /// <summary>True when somebody asked to cancel (as opposed to the caller leaving).</summary>
        public bool Cancelled { get; private set; }

        public void Cancel()
        {
            Cancelled = true;
            _cts.Cancel();
        }

        public void Dispose()
        {
            owner._running.TryRemove(Run.Id, out _);
            _cts.Dispose();
        }
    }

    public Running Begin(ResponseRun run, Guid accountId, CancellationToken ct)
    {
        var running = new Running(this, run, accountId, ct);
        _running[run.Id] = running;
        return running;
    }

    /// <summary>The run of <paramref name="id"/> when it belongs to <paramref name="accountId"/>.</summary>
    public Running? Find(string id, Guid accountId) => _running.TryGetValue(id, out var running) && running.AccountId == accountId ? running : null;
}
