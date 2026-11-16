using Grpc.Core;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Contracts.Engine.V1;
using EngineGrpc = ServeurIa.Contracts.Engine.V1.Engine;

namespace ServeurIa.Engine.Sdk;

internal sealed class EngineService(
    EngineLaunch launch,
    EngineOptions options,
    EngineStateTracker state,
    IHostApplicationLifetime lifetime,
    IOptions<HostOptions> hostOptions,
    ILogger<EngineService> logger) : EngineGrpc.EngineBase
{
    public override Task<EngineDescription> Describe(DescribeRequest request, ServerCallContext context)
    {
        var description = new EngineDescription { Id = launch.EngineId, Module = options.Module, Version = options.Version };
        description.Capabilities.AddRange(options.Capabilities);
        description.Models.AddRange(state.Models);
        return Task.FromResult(description);
    }

    public override Task<HealthReport> Health(HealthRequest request, ServerCallContext context) =>
        Task.FromResult(state.ToReport());

    public override Task<ShutdownReply> Shutdown(ShutdownRequest request, ServerCallContext context)
    {
        var grace = TimeSpan.FromSeconds(Math.Max(1, request.GraceSeconds));
        logger.LogInformation("shutdown requested, grace {Grace}s", grace.TotalSeconds);
        hostOptions.Value.ShutdownTimeout = grace;
        // Reply first: stopping starts shortly after this handler returns.
        _ = Task.Run(async () =>
        {
            await Task.Delay(100);
            lifetime.StopApplication();
        });
        return Task.FromResult(new ShutdownReply());
    }
}
