using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

public sealed class AudioModule : IBrainModule
{
    public string Id => "audio";

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<AudioOptions>(configuration.GetSection("Audio"));
        services.Configure<FormOptions>(o => o.MultipartBodyLengthLimit = TranscriptionEndpoints.MaxUploadBytes);
        services.AddSingleton<IModelContributor, AudioModel>();
        services.AddSingleton<AudioEngineClient>();
        services.AddSingleton<SpeechModels>();
        services.AddSingleton<TranscriptionPipeline>();
        services.AddScoped<PersonRegistry>();
        services.AddScoped<VoiceImportService>();
        services.AddScoped<SummaryService>();
        services.AddScoped<SpeechService>();
        services.AddHostedService<InterruptedTranscriptions>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var audio = endpoints.MapGroup("/api/audio")
            .WithTags("Audio")
            .RequireAuthorization(Scopes.Policy(Scopes.Audio))
            .WithAudioErrors();
        audio.MapTranscriptionEndpoints();
        audio.MapPersonEndpoints();
        audio.MapVoiceImportEndpoints();
        audio.MapVoiceEndpoints();
        audio.MapGet("/models", (SpeechModels models, CancellationToken ct) => models.ListAsync(ct));
        endpoints.MapOpenAiAudioEndpoints();
    }

    /// <summary>Tasks left running by a restart are failed by the core; their transcriptions must not stay "Running".</summary>
    private sealed class InterruptedTranscriptions(IServiceScopeFactory scopes) : IHostedService
    {
        public async Task StartAsync(CancellationToken cancellationToken)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            await db.Set<Transcription>().IgnoreQueryFilters()
                .Where(t => t.Status == TranscriptionStatus.Queued || t.Status == TranscriptionStatus.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(t => t.Status, TranscriptionStatus.Failed).SetProperty(t => t.Error, "interrupted by restart"), cancellationToken);
        }

        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}
