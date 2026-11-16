using ServeurIa.Brain.Access;
using ServeurIa.Brain.Endpoints;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure;
using ServeurIa.Infrastructure.Models;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Llm;

var builder = WebApplication.CreateBuilder(args);
builder.Configuration.AddEnvironmentVariables("SERVEURIA_");

builder.Services
    .AddPersistence()
    .AddAccess()
    .AddModelStore()
    .AddEngineRuntime(builder.Configuration)
    .AddBrainApi();

IBrainModule[] modules = [new LlmModule(), new AudioModule()];
foreach (var module in modules)
{
    module.AddServices(builder.Services, builder.Configuration);
    builder.Services.AddSingleton(module);
}

var app = builder.Build();
await app.Services.InitializePersistenceAsync();

app.UseBrainPipeline();
app.MapGet("/health", () => Results.Ok(new { status = "ok" }));
app.MapBrainApi();
app.MapEngineRuntimeEndpoints();
foreach (var module in app.Services.GetServices<IBrainModule>())
{
    module.MapEndpoints(app);
}

app.Run();

public partial class Program;
