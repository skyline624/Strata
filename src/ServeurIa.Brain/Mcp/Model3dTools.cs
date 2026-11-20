#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using System.Text.Json;
using Microsoft.AspNetCore.Authorization;
using ModelContextProtocol;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Modules.Model3d;

namespace ServeurIa.Brain.Mcp;

public sealed record StartedModel3d([property: Description("Id of the task. Poll model3d_status with it until the state is Succeeded, Failed or Cancelled.")] Guid TaskId);

public sealed record Model3dStatus(
    Guid TaskId,
    [property: Description("Queued, Running, Succeeded, Failed or Cancelled.")] string State,
    string? Stage,
    [property: Description("Library id of the GLB made. Only once the state is Succeeded.")] Guid? MediaId,
    [property: Description("Where the GLB can be downloaded. Only once the state is Succeeded.")] string? MediaUrl,
    string? Error);

/// <summary>3D models with TRELLIS.2 or Pixal3D. Same service as <c>/api/3d</c>; generation is asynchronous.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Model3d)]
public sealed class Model3dTools(Model3dService models, ITaskService tasks, ICurrentAccount current)
{
    [McpServerTool(Name = "model3d_generate", Title = "Generate a 3D model", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Start the making of a textured 3D model (GLB) from a library image, or with mesh_media_id (TRELLIS.2 only) the texturing of an existing library mesh from that image. It returns at once: it takes minutes on the GPU. Poll model3d_status until the state is Succeeded; the GLB is then at its media_url. Engines: trellis2 (default; GET /api/3d/options lists what each accepts) or pixal3d (two GPUs, higher detail, its own resolutions, steps, guidance and field of view).")]
    public Task<StartedModel3d> Generate(
        [Description("Library id of the image the model looks like (its front view).")] Guid image_media_id,
        [Description("Engine: trellis2 (default) or pixal3d.")] string? engine = null,
        [Description("Library id of a GLB mesh to texture from the image. Omit to make a new model. In this mode view_*, symmetric and faces are refused.")] Guid? mesh_media_id = null,
        [Description("Library id of an image of the back of the object. Not for texturing.")] Guid? view_back_media_id = null,
        [Description("Library id of an image of the left side of the object. Not for texturing.")] Guid? view_left_media_id = null,
        [Description("Library id of an image of the right side of the object. Not for texturing.")] Guid? view_right_media_id = null,
        [Description("trellis2 only: complete the missing side by mirroring the other: needs view_left_media_id or view_right_media_id. Default false.")] bool? symmetric = null,
        [Description("Quality. trellis2: 512 (default), 1024, 1024_cascade or 1536_cascade; higher needs more GPU memory; texturing accepts 512 or 1024. pixal3d: 1024_cascade only (1536 does not fit the GPUs).")] string? resolution = null,
        [Description("Seed for a repeatable result, 0 or more. Default 42.")] int? seed = null,
        [Description("Face count the mesh is reduced to, 10000 to 1000000. Default 100000 (trellis2) or 1000000 (pixal3d). Not for texturing.")] int? faces = null,
        [Description("Texture size in pixels: 1024, 2048 or 4096. Default 1024 (trellis2) or 4096 (pixal3d).")] int? texture_size = null,
        [Description("Cut the object out of its background first. Default true.")] bool? remove_background = null,
        [Description("pixal3d only: sampling steps of the structure stage, 4 to 50. Default 12.")] int? structure_steps = null,
        [Description("pixal3d only: sampling steps of the shape stage, 4 to 50. Default 12.")] int? shape_steps = null,
        [Description("pixal3d only: sampling steps of the texture stage, 4 to 50. Default 12.")] int? texture_steps = null,
        [Description("pixal3d only: guidance of the structure stage, 1 to 15. Default 7.5.")] double? structure_guidance = null,
        [Description("pixal3d only: guidance of the shape stage, 1 to 15. Default 7.5.")] double? shape_guidance = null,
        [Description("pixal3d only: guidance of the texture stage, 1 to 15. Default 1.")] double? texture_guidance = null,
        [Description("pixal3d only: horizontal field of view of the picture in degrees, 10 to 120. Default: estimated from the image (single image) or 20 (side views).")] double? fov = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var views = new Dictionary<string, Guid>();
            if (view_back_media_id is { } back)
            {
                views["arriere"] = back;
            }

            if (view_left_media_id is { } left)
            {
                views["gauche"] = left;
            }

            if (view_right_media_id is { } right)
            {
                views["droite"] = right;
            }

            var steps = structure_steps is null && shape_steps is null && texture_steps is null ? null : new StageSteps(structure_steps, shape_steps, texture_steps);
            var guidance = structure_guidance is null && shape_guidance is null && texture_guidance is null ? null : new StageGuidance(structure_guidance, shape_guidance, texture_guidance);
            var body = new Model3dRequest(image_media_id, mesh_media_id, views.Count > 0 ? views : null, symmetric, resolution, seed, faces, texture_size, remove_background, engine, steps, guidance, fov);
            return new StartedModel3d(await models.StartAsync(current.AccountId!.Value, body, ct));
        });

    [McpServerTool(Name = "model3d_status", Title = "3D model status", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("Show the state of a model3d_generate task and, once it has succeeded, where to download the GLB.")]
    public Task<Model3dStatus> Status([Description("Id returned by model3d_generate.")] Guid task_id, CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var task = await tasks.GetAsync(task_id, ct);
            if (task is null || task.AccountId != current.AccountId || task.Module != Model3dService.Module)
            {
                throw new McpException("Unknown 3D task.");
            }

            Guid? mediaId = null;
            if (task.ResultJson is { } json)
            {
                using var doc = JsonDocument.Parse(json);
                mediaId = doc.RootElement.GetProperty("mediaId").GetGuid();
            }

            return new Model3dStatus(task.Id, task.State.ToString(), task.Stage, mediaId, mediaId is { } id ? $"/api/media/{id}" : null, task.Error);
        });
}
