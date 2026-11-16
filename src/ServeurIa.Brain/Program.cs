using ServeurIa.Core.Modules;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Llm;

var builder = WebApplication.CreateBuilder(args);

IBrainModule[] modules = [new LlmModule(), new AudioModule()];
foreach (var module in modules)
{
    module.AddServices(builder.Services, builder.Configuration);
}

var app = builder.Build();

app.MapGet("/health", () => Results.Ok(new { status = "ok" }));
foreach (var module in modules)
{
    module.MapEndpoints(app);
}

app.Run();

public partial class Program;
