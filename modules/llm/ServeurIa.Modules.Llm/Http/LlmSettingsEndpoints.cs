using ServeurIa.Core.Settings;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Responses;

namespace ServeurIa.Modules.Llm.Http;

public sealed record LlmSettingsView(string? TranslationModel, int ResponsesRetentionDays);

/// <summary>Null leaves a value as it is; an empty <see cref="TranslationModel"/> clears it (translation then uses the running model, else Strata).</summary>
public sealed record UpdateLlmSettings(string? TranslationModel, int? ResponsesRetentionDays);

/// <summary><c>/api/llm/settings</c> (admin): the model that translates for the LibreTranslate routes, and how long stored Responses are kept.</summary>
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

            if (body.ResponsesRetentionDays is { } days)
            {
                await settings.SetAsync(ResponseStore.RetentionKey, days, ct);
            }

            return Results.Ok(await ReadAsync(settings, ct));
        });
    }

    private static async Task<LlmSettingsView> ReadAsync(ISettingsStore settings, CancellationToken ct) => new(
        await settings.GetAsync<string>(ModelRouter.TranslationModelKey, ct) is { Length: > 0 } model ? model : null,
        await ResponseStore.RetentionDaysAsync(settings, ct));
}
