using ServeurIa.Brain.Access;
using ServeurIa.Brain.Endpoints;
using ServeurIa.Brain.Hosting;
using ServeurIa.Brain.Mcp;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Models;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Image;
using ServeurIa.Modules.Llm;
using ServeurIa.Modules.Model3d;
using ServeurIa.Modules.Music;
using ServeurIa.Modules.Osint;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Video;

var builder = WebApplication.CreateBuilder(args);
builder.Configuration.AddEnvironmentVariables("SERVEURIA_");
builder.ConfigureListeners();

builder.Services
    .AddPersistence()
    .AddAccess()
    .AddModelStore()
    .AddMediaLibrary(builder.Configuration)
    .AddEngineRuntime(builder.Configuration)
    .AddBrainApi()
    .AddBrainMcp();

IBrainModule[] modules = [new LlmModule(), new AudioModule(), new VideoModule(), new ImageModule(), new MusicModule(), new Model3dModule(), new SearchModule(), new OsintModule()];
foreach (var module in modules)
{
    module.AddServices(builder.Services, builder.Configuration);
    builder.Services.AddSingleton(module);
}

var app = builder.Build();
await app.Services.InitializePersistenceAsync();

app.UseForwardedHeadersWhenConfigured();
var console = app.UseConsoleFiles();
app.UseBrainPipeline();
app.MapGet("/health", () => Results.Ok(new { status = "ok" }));
app.MapBrainApi();
app.MapEngineRuntimeEndpoints();
app.MapBrainMcp();
foreach (var module in app.Services.GetServices<IBrainModule>())
{
    module.MapEndpoints(app);
}

if (console is not null)
{
    app.MapMethods("/mockups/osint.html", [HttpMethods.Get, HttpMethods.Head], () => Results.Redirect("/osint"));
    app.MapConsoleFallback(console);
}

app.Run();

public partial class Program;
