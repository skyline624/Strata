using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Tasks;

namespace ServeurIa.Tests.Brain;

public class TaskTests
{
    [Fact]
    public async Task TaskGoesFromQueuedToSucceededWithProgress()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        var tasks = factory.Services.GetRequiredService<ITaskService>();
        var created = await tasks.CreateAsync(await factory.AccountIdAsync("boss"), "core", "demo", TaskPriority.Interactive, default);
        Assert.Equal(TaskState.Queued, created.State);

        Assert.True(await tasks.StartAsync(created.Id, default));
        await tasks.ReportProgressAsync(created.Id, 5, 10, "half", default);
        var viaApi = await BrainFactory.Json(await admin.GetAsync($"/api/tasks/{created.Id}"));
        Assert.Equal("Running", viaApi.GetProperty("state").GetString());
        Assert.Equal(5, viaApi.GetProperty("progressDone").GetInt64());
        Assert.Equal("half", viaApi.GetProperty("stage").GetString());

        await tasks.CompleteAsync(created.Id, """{"ok":true}""", default);
        await tasks.FailAsync(created.Id, "too late", default);

        var done = await tasks.GetAsync(created.Id, default);
        Assert.Equal(TaskState.Succeeded, done!.State);
        Assert.Equal("""{"ok":true}""", done.ResultJson);
        Assert.Null(done.Error);
        Assert.NotNull(done.EndedAt);
    }

    [Fact]
    public async Task CancellingAQueuedTaskNeverRunsIt()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        var tasks = factory.Services.GetRequiredService<ITaskService>();
        var created = await tasks.CreateAsync(await factory.AccountIdAsync("boss"), "core", "demo", TaskPriority.Batch, default);

        var response = await admin.PostAsync($"/api/tasks/{created.Id}/cancel", null);

        Assert.Equal(HttpStatusCode.NoContent, response.StatusCode);
        Assert.True(tasks.TokenFor(created.Id).IsCancellationRequested);
        Assert.False(await tasks.StartAsync(created.Id, default));
        Assert.Equal(TaskState.Cancelled, (await tasks.GetAsync(created.Id, default))!.State);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.PostAsync($"/api/tasks/{created.Id}/cancel", null)).StatusCode);
    }

    [Fact]
    public async Task RunExecutesWorkAndRecordsItsOutcome()
    {
        using var factory = new BrainFactory();
        using var client = factory.CreateClient();
        var tasks = factory.Services.GetRequiredService<ITaskService>();
        using var admin = await factory.AdminAsync("boss");
        var account = await factory.AccountIdAsync("boss");

        var ok = await tasks.CreateAsync(account, "core", "ok", TaskPriority.Batch, default);
        tasks.Run(ok.Id, async (progress, _) =>
        {
            await progress.ReportAsync(1, 1, "work");
            return "42";
        });
        var bad = await tasks.CreateAsync(account, "core", "bad", TaskPriority.Batch, default);
        tasks.Run(bad.Id, (_, _) => throw new InvalidOperationException("boom"));
        var cancelled = await tasks.CreateAsync(account, "core", "wait", TaskPriority.Batch, default);
        tasks.Run(cancelled.Id, async (_, token) =>
        {
            await Task.Delay(Timeout.Infinite, token);
            return null;
        });

        Assert.True(await BrainFactory.WaitUntil(async () => (await tasks.GetAsync(ok.Id, default))!.IsTerminal));
        Assert.True(await BrainFactory.WaitUntil(async () => (await tasks.GetAsync(bad.Id, default))!.IsTerminal));
        Assert.True(await BrainFactory.WaitUntil(async () => (await tasks.GetAsync(cancelled.Id, default))!.State == TaskState.Running));
        Assert.True(await tasks.CancelAsync(cancelled.Id, default));
        Assert.True(await BrainFactory.WaitUntil(async () => (await tasks.GetAsync(cancelled.Id, default))!.IsTerminal));

        var okInfo = (await tasks.GetAsync(ok.Id, default))!;
        Assert.Equal(TaskState.Succeeded, okInfo.State);
        Assert.Equal("42", okInfo.ResultJson);
        var badInfo = (await tasks.GetAsync(bad.Id, default))!;
        Assert.Equal(TaskState.Failed, badInfo.State);
        Assert.Equal("boom", badInfo.Error);
        Assert.Equal(TaskState.Cancelled, (await tasks.GetAsync(cancelled.Id, default))!.State);
    }

    [Fact]
    public async Task FinishedTasksAreDroppedFromMemory()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        var tasks = factory.Services.GetRequiredService<TaskService>();
        tasks.EntryRetention = TimeSpan.FromMilliseconds(100);
        var account = await factory.AccountIdAsync("boss");
        var done = await tasks.CreateAsync(account, "core", "done", TaskPriority.Batch, default);
        var cancelled = await tasks.CreateAsync(account, "core", "cancelled", TaskPriority.Batch, default);
        var running = await tasks.CreateAsync(account, "core", "running", TaskPriority.Batch, default);

        await tasks.StartAsync(done.Id, default);
        await tasks.CompleteAsync(done.Id, null, default);
        await tasks.CancelAsync(cancelled.Id, default);
        await tasks.StartAsync(running.Id, default);

        // Only the unfinished task keeps its in-memory state; the rows stay readable.
        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(tasks.TrackedEntries == 1)));
        Assert.Equal(TaskState.Succeeded, (await tasks.GetAsync(done.Id, default))!.State);
        Assert.False(await tasks.CancelAsync(done.Id, default));
        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(tasks.TrackedEntries == 1)));
    }

    [Fact]
    public async Task ServerSentEventsEmitTheCurrentStateThenEachChange()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        var tasks = factory.Services.GetRequiredService<ITaskService>();
        var created = await tasks.CreateAsync(await factory.AccountIdAsync("boss"), "core", "demo", TaskPriority.Batch, default);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));

        using var response = await admin.GetAsync($"/api/tasks/{created.Id}/events", HttpCompletionOption.ResponseHeadersRead, timeout.Token);
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(timeout.Token));

        var events = new List<JsonElement>();
        events.Add(await ReadEventAsync(reader, timeout.Token));
        await tasks.StartAsync(created.Id, default);
        await tasks.CompleteAsync(created.Id, null, default);
        while (events[^1].GetProperty("state").GetString() != "Succeeded")
        {
            events.Add(await ReadEventAsync(reader, timeout.Token));
        }

        Assert.Equal("Queued", events[0].GetProperty("state").GetString());
        Assert.True(events.Count >= 2);
    }

    [Fact]
    public async Task AnAccountOnlySeesAndControlsItsOwnTasks()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        await factory.CreateAccountAsync(admin, "alice");
        await factory.CreateAccountAsync(admin, "bob");
        using var alice = await factory.LoginAsync("alice");
        using var bob = await factory.LoginAsync("bob");
        var tasks = factory.Services.GetRequiredService<ITaskService>();
        var aliceTask = await tasks.CreateAsync(await factory.AccountIdAsync("alice"), "core", "demo", TaskPriority.Batch, default);

        Assert.Equal(1, (await alice.GetFromJsonAsync<JsonElement>("/api/tasks")).GetArrayLength());
        Assert.Equal(0, (await bob.GetFromJsonAsync<JsonElement>("/api/tasks")).GetArrayLength());
        Assert.Equal(0, (await admin.GetFromJsonAsync<JsonElement>("/api/tasks")).GetArrayLength());
        Assert.Equal(HttpStatusCode.OK, (await alice.GetAsync($"/api/tasks/{aliceTask.Id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/tasks/{aliceTask.Id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/tasks/{aliceTask.Id}/events")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsync($"/api/tasks/{aliceTask.Id}/cancel", null)).StatusCode);
        Assert.Equal(TaskState.Queued, (await tasks.GetAsync(aliceTask.Id, default))!.State);
    }

    private static async Task<JsonElement> ReadEventAsync(StreamReader reader, CancellationToken ct)
    {
        while (await reader.ReadLineAsync(ct) is { } line)
        {
            if (line.StartsWith("data:", StringComparison.Ordinal))
            {
                return JsonDocument.Parse(line["data:".Length..].Trim()).RootElement.Clone();
            }
        }

        throw new InvalidOperationException("event stream ended early");
    }
}
