using ServeurIa.Core.Settings;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Responses;

namespace ServeurIa.Modules.Llm.Http;

public sealed record LlmSettingsView(string? TranslationModel, int ResponsesRetentionDays, string? DefaultModel);

/// <summary>Null leaves a value as it is. An empty model id clears the corresponding preference.</summary>
public sealed record UpdateLlmSettings(string? TranslationModel, int? ResponsesRetentionDays, string? DefaultModel = null);

/// <summary><c>/api/llm/settings</c> (admin): model preferences and retention for stored Responses.</summary>
public static class LlmSettingsEndpoints
{
    private const int MaxRetentionDays = 3650;

    public static void Map(RouteGroupBuilder group)
    {
        group.MapGet("/", async (ISettingsStore settings, CancellationToken ct) => await ReadAsync(settings, ct));

        group.MapPut("/", async (UpdateLlmSettings body, ISettingsStore settings, CancellationToken ct) =>
        {
            if (body.ResponsesRetentionDays is < 0 or > MaxRetentionDays)
            {
                return Results.ValidationProblem(new Dictionary<string, string[]> { ["responsesRetentionDays"] = [$"Between 0 (store nothing) and {MaxRetentionDays} days."] });
            }

            if (body.TranslationModel is not null)
            {
                await settings.SetAsync(ModelRouter.TranslationModelKey, body.TranslationModel.Trim(), ct);
            }

            if (body.DefaultModel is not null)
            {
                await settings.SetAsync(ModelRouter.DefaultModelKey, body.DefaultModel.Trim(), ct);
            }

            if (body.ResponsesRetentionDays is { } days)
            {
                await settings.SetAsync(ResponseStore.RetentionKey, days, ct);
            }

            return Results.Ok(await ReadAsync(settings, ct));
        });
    }

    private static async Task<LlmSettingsView> ReadAsync(ISettingsStore settings, CancellationToken ct) => new(
        await settings.GetAsync<string>(ModelRouter.TranslationModelKey, ct) is { Length: > 0 } model ? model : null,
        await ResponseStore.RetentionDaysAsync(settings, ct),
        await settings.GetAsync<string>(ModelRouter.DefaultModelKey, ct) is { Length: > 0 } modelDefault ? modelDefault : null);
}
