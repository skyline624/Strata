using Microsoft.AspNetCore.Http.HttpResults;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Brain.Endpoints;

public static class TaskEndpoints
{
    /// <summary>Every signed-in account (cookie or key) sees and cancels only its own tasks.</summary>
    public static RouteGroupBuilder MapTaskEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/tasks").WithTags("Tasks").RequireAuthorization();

        group.MapGet("/", (ITaskService tasks, ICurrentAccount current, CancellationToken ct) =>
            tasks.ListAsync(current.AccountId!.Value, ct));

        group.MapGet("/{id:guid}", async Task<Results<Ok<TaskInfo>, NotFound>> (Guid id, ITaskService tasks, ICurrentAccount current, CancellationToken ct) =>
            await Own(tasks, current, id, ct) is { } task ? TypedResults.Ok(task) : TypedResults.NotFound());

        group.MapPost("/{id:guid}/cancel", async Task<Results<NoContent, NotFound, ProblemHttpResult>> (Guid id, ITaskService tasks, ICurrentAccount current, CancellationToken ct) =>
        {
            if (await Own(tasks, current, id, ct) is null)
            {
                return TypedResults.NotFound();
            }

            return await tasks.CancelAsync(id, ct)
                ? TypedResults.NoContent()
                : TypedResults.Problem(statusCode: StatusCodes.Status409Conflict, title: "Task already finished");
        });

        // Server-sent events: the current state, then every change until the task ends.
        group.MapGet("/{id:guid}/events", async Task<IResult> (Guid id, ITaskService tasks, ICurrentAccount current, CancellationToken ct) =>
            await Own(tasks, current, id, ct) is null
                ? TypedResults.NotFound()
                : TypedResults.ServerSentEvents(tasks.WatchAsync(id, ct), "task"));

        return api;
    }

    private static async Task<TaskInfo?> Own(ITaskService tasks, ICurrentAccount current, Guid id, CancellationToken ct) =>
        await tasks.GetAsync(id, ct) is { } task && task.AccountId == current.AccountId ? task : null;
}
