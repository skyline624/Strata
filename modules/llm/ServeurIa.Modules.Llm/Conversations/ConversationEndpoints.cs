using System.Text.Json;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Modules.Llm.Conversations;

public sealed record ConversationView(Guid Id, string Title, string? Model, DateTimeOffset CreatedAt, DateTimeOffset UpdatedAt);

public sealed record MessageView(Guid Id, string Role, string Content, string? Reasoning, IReadOnlyList<string> Images, DateTimeOffset CreatedAt);

public sealed record ConversationDetail(Guid Id, string Title, string? Model, DateTimeOffset CreatedAt, DateTimeOffset UpdatedAt, IReadOnlyList<MessageView> Messages);

public sealed record CreateConversation(string? Title, string? Model, bool GuidePrompt = false);

public sealed record UpdateConversation(string? Title, string? Model);

public sealed record AddMessage(string? Role, string? Content, string? Reasoning, IReadOnlyList<string>? Images);

/// <summary>
/// <c>/api/llm/conversations</c>: the chats of the signed-in account. The console generates through <c>/v1/chat/completions</c>
/// and saves each message here; the account filter on the entities keeps accounts apart.
/// </summary>
public static class ConversationEndpoints
{
    public const int MaxImages = 8;
    private const int MaxContentChars = 1_000_000;
    private const int MaxImageChars = 28 * 1024 * 1024; // a 20 MB image in base64
    private const int TitleChars = 60;

    public static void Map(RouteGroupBuilder group)
    {
        group.MapGet("/", async (BrainDbContext db, CancellationToken ct) =>
            (await db.Set<Conversation>().OrderByDescending(c => c.UpdatedAt).ToListAsync(ct)).Select(ToView));

        group.MapPost("/", async (CreateConversation body, BrainDbContext db, ICurrentAccount account, TimeProvider time, CancellationToken ct) =>
        {
            var now = time.GetUtcNow();
            var conversation = new Conversation
            {
                AccountId = account.AccountId!.Value,
                Title = body.Title?.Trim() ?? "",
                Model = body.Model,
                CreatedAt = now,
                UpdatedAt = now,
            };
            db.Add(conversation);
            if (body.GuidePrompt)
            {
                db.Add(new ConversationMessage
                {
                    ConversationId = conversation.Id,
                    AccountId = conversation.AccountId,
                    Position = 1,
                    Role = "system",
                    Content = "Help the user write a production prompt for their chosen image, video or music engine. " +
                        "Use their draft and attached references. Ask one concrete question at a time, at most three per revision. " +
                        "When the requirements are clear or the user asks to finish, return a directly usable prompt. " +
                        "Keep their language and preserve their choices when they request a correction.",
                    CreatedAt = now,
                });
            }
            await db.SaveChangesAsync(ct);
            return TypedResults.Created($"/api/llm/conversations/{conversation.Id}", ToView(conversation));
        });

        group.MapGet("/{id:guid}", async Task<Results<Ok<ConversationDetail>, NotFound>> (Guid id, BrainDbContext db, CancellationToken ct) =>
        {
            if (await db.Set<Conversation>().FirstOrDefaultAsync(c => c.Id == id, ct) is not { } c)
            {
                return TypedResults.NotFound();
            }

            var messages = await db.Set<ConversationMessage>().Where(m => m.ConversationId == id).OrderBy(m => m.Position).ToListAsync(ct);
            return TypedResults.Ok(new ConversationDetail(c.Id, c.Title, c.Model, c.CreatedAt, c.UpdatedAt, [.. messages.Select(ToView)]));
        });

        group.MapPatch("/{id:guid}", async Task<Results<Ok<ConversationView>, NotFound>> (Guid id, UpdateConversation body, BrainDbContext db, CancellationToken ct) =>
        {
            if (await db.Set<Conversation>().FirstOrDefaultAsync(c => c.Id == id, ct) is not { } c)
            {
                return TypedResults.NotFound();
            }

            c.Title = body.Title?.Trim() ?? c.Title;
            c.Model = body.Model ?? c.Model;
            await db.SaveChangesAsync(ct);
            return TypedResults.Ok(ToView(c));
        });

        group.MapDelete("/{id:guid}", async Task<Results<NoContent, NotFound>> (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<Conversation>().Where(c => c.Id == id).ExecuteDeleteAsync(ct) > 0 ? TypedResults.NoContent() : TypedResults.NotFound());

        group.MapPost("/{id:guid}/messages", async Task<Results<Created<MessageView>, NotFound, ValidationProblem>> (
            Guid id, AddMessage body, BrainDbContext db, ICurrentAccount account, TimeProvider time, CancellationToken ct) =>
        {
            if (Validate(body) is { } problem)
            {
                return TypedResults.ValidationProblem(problem);
            }

            if (await db.Set<Conversation>().FirstOrDefaultAsync(c => c.Id == id, ct) is not { } conversation)
            {
                return TypedResults.NotFound();
            }

            var now = time.GetUtcNow();
            var images = body.Images ?? [];
            var message = new ConversationMessage
            {
                ConversationId = id,
                AccountId = conversation.AccountId,
                Position = (await db.Set<ConversationMessage>().Where(m => m.ConversationId == id).MaxAsync(m => (int?)m.Position, ct) ?? 0) + 1,
                Role = body.Role!,
                Content = body.Content ?? "",
                Reasoning = string.IsNullOrEmpty(body.Reasoning) ? null : body.Reasoning,
                ImagesJson = images.Count > 0 ? JsonSerializer.Serialize(images) : null,
                CreatedAt = now,
            };
            db.Add(message);
            conversation.UpdatedAt = now;
            if (conversation.Title.Length == 0 && message.Role == "user")
            {
                conversation.Title = TitleOf(message.Content, images.Count > 0);
            }

            await db.SaveChangesAsync(ct);
            return TypedResults.Created($"/api/llm/conversations/{id}", ToView(message));
        });
    }

    private static Dictionary<string, string[]>? Validate(AddMessage body)
    {
        var errors = new Dictionary<string, string[]>();
        if (body.Role is not ("user" or "assistant"))
        {
            errors["role"] = ["The role must be 'user' or 'assistant'."];
        }

        if (body.Content?.Length > MaxContentChars)
        {
            errors["content"] = ["The message is too long."];
        }

        if (body.Images is { } images && (images.Count > MaxImages || images.Any(i => !i.StartsWith("data:image/", StringComparison.Ordinal) || i.Length > MaxImageChars)))
        {
            errors["images"] = [$"At most {MaxImages} images, as image data URIs of 20 MB or less."];
        }

        if (string.IsNullOrEmpty(body.Content) && body.Images is not { Count: > 0 } && string.IsNullOrEmpty(body.Reasoning))
        {
            errors["content"] = ["The message is empty."];
        }

        return errors.Count > 0 ? errors : null;
    }

    private static string TitleOf(string content, bool hasImage)
    {
        var line = content.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).FirstOrDefault() ?? (hasImage ? "Image" : "");
        return line.Length > TitleChars ? line[..TitleChars].TrimEnd() + "…" : line;
    }

    private static ConversationView ToView(Conversation c) => new(c.Id, c.Title, c.Model, c.CreatedAt, c.UpdatedAt);

    private static MessageView ToView(ConversationMessage m) => new(
        m.Id,
        m.Role,
        m.Content,
        m.Reasoning,
        m.ImagesJson is null ? [] : JsonSerializer.Deserialize<string[]>(m.ImagesJson) ?? [],
        m.CreatedAt);
}
