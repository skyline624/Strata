#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using System.Text.Json;
using Microsoft.AspNetCore.Authorization;
using Microsoft.EntityFrameworkCore;
using ModelContextProtocol;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Image;
using ServeurIa.Modules.Image.Domain;

namespace ServeurIa.Brain.Mcp;

public sealed record StartedGeneration(
    [property: Description("Id of the generation. Poll image_list_generations, or the task, until its state is Succeeded, Failed or Cancelled.")] Guid Id,
    [property: Description("Id of the task that reports progress (GET /api/tasks/{id}).")] Guid TaskId,
    string State);

public sealed record GenerationSummary(
    Guid Id,
    string Model,
    [property: Description("Queued, Running, Succeeded, Failed or Cancelled.")] string State,
    string? Prompt,
    [property: Description("Library ids of the images made so far; the list grows while the generation runs.")] IReadOnlyList<Guid> MediaIds,
    [property: Description("Where each image can be downloaded.")] IReadOnlyList<string> MediaUrls,
    [property: Description("Seed of the first image; image i used seed + i.")] long? Seed,
    string? Error,
    DateTimeOffset CreatedAt);

public sealed record GenerationList(IReadOnlyList<GenerationSummary> Generations);

/// <summary>Image generation and the generation library. Same service as <c>/api/image</c>; generation is asynchronous.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Image)]
public sealed class ImageTools(GenerationService generations, BrainDbContext db, ICurrentAccount current)
{
    [McpServerTool(Name = "image_generate", Title = "Generate images", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Start the generation of one or more images from a text prompt, optionally edited from a library image. It returns at once: a batch takes minutes. Poll image_list_generations until the state is Succeeded; the images are then at their media_urls (they appear one by one while it runs).")]
    public Task<StartedGeneration> GenerateImage(
        [Description("What the image shows.")] string prompt,
        [Description("Image model id (for example qwen-image-2.1). Omit for the first available one.")] string? model = null,
        [Description("What to avoid.")] string? negative_prompt = null,
        [Description("Library id of an image to transform (image-to-image).")] Guid? edit_media_id = null,
        [Description("Image-to-image strength from 0 to 1 (higher changes more). Only with edit_media_id.")] float? strength = null,
        [Description("Width in pixels. Omit for the model default.")] uint? width = null,
        [Description("Height in pixels. Omit for the model default.")] uint? height = null,
        [Description("Denoising steps. Omit for the model default.")] uint? steps = null,
        [Description("Guidance scale. Omit for the model default.")] float? guidance = null,
        [Description("Seed for a repeatable result; image i of a batch uses seed + i. Omit for a random one.")] long? seed = null,
        [Description("Number of images, 1 to 8. Default 1.")] uint? count = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var body = new GenerationBody(
                Model: model,
                Prompt: prompt,
                NegativePrompt: negative_prompt,
                References: edit_media_id is { } edit ? [new ReferenceBody(edit, "edit")] : null,
                Strength: strength,
                Width: width,
                Height: height,
                Steps: steps,
                Guidance: guidance,
                Seed: seed,
                Count: count);
            var generation = await generations.StartAsync(current.AccountId!.Value, body, ct);
            return new StartedGeneration(generation.Id, generation.TaskId, generation.State.ToString());
        });

    [McpServerTool(Name = "image_list_generations", Title = "List image generations", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the image generations of the account, newest first, with their state and the URLs of the images made so far.")]
    public Task<GenerationList> ListGenerations(
        [Description("Only this state: Queued, Running, Succeeded, Failed or Cancelled.")] string? state = null,
        [Description("How many to return, 1 to 100. Default 20.")] int limit = 20,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var rows = db.Set<Generation>().AsQueryable();
            if (state is { Length: > 0 })
            {
                var parsed = Enum.TryParse<JobState>(state, ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw new McpException("Unknown state.");
                rows = rows.Where(x => x.State == parsed);
            }

            var list = await rows.OrderByDescending(x => x.CreatedAt).Take(Math.Clamp(limit, 1, 100)).ToListAsync(ct);
            return new GenerationList([.. list.Select(x =>
            {
                var ids = Views.MediaIds(x);
                return new GenerationSummary(x.Id, x.ModelId, x.State.ToString(), PromptOf(x), ids, [.. ids.Select(m => $"/api/media/{m}")], x.Seed, x.Error, x.CreatedAt);
            })]);
        });

    private static string? PromptOf(Generation generation)
    {
        using var doc = JsonDocument.Parse(generation.ParamsJson);
        return doc.RootElement.TryGetProperty("prompt", out var p) ? p.GetString() : null;
    }
}
