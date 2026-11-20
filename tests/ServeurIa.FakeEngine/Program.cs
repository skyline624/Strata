using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Engine.Sdk;
using ServeurIa.FakeEngine;

// Env knobs: FAKE_ENGINE_STARTUP_DELAY_MS, FAKE_ENGINE_VRAM_MIB, FAKE_ENGINE_CRASH_AFTER_MS, FAKE_ENGINE_TOKEN_DELAY_MS,
// FAKE_ENGINE_VIDEO_STEP_MS (default 20, also the image, music and 3D engines), FAKE_ENGINE_IGNORE_SHUTDOWN (1: the Shutdown RPC answers but the engine keeps running).
return await EngineHost.RunAsync(
    args,
    new EngineOptions { Module = "fake", Version = "0.1.0", Capabilities = ["llm", "audio", "video", "image", "music", "3d"] },
    builder =>
    {
        builder.Services.AddSingleton<FakeLlmService>().AddSingleton<FakeAudioService>().AddSingleton<FakeVideoService>().AddSingleton<FakeImageService>().AddSingleton<FakeMusicService>().AddSingleton<FakeModel3dService>();
        if (FakeEnv.Int("FAKE_ENGINE_IGNORE_SHUTDOWN", 0) == 1)
        {
            builder.Services.AddGrpc(o => o.Interceptors.Add<IgnoreShutdownInterceptor>());
        }
    },
    app =>
    {
        app.MapGrpcService<FakeLlmService>();
        app.MapGrpcService<FakeAudioService>();
        app.MapGrpcService<FakeVideoService>();
        app.MapGrpcService<FakeImageService>();
        app.MapGrpcService<FakeMusicService>();
        app.MapGrpcService<FakeModel3dService>();
        app.Logger.LogInformation(
            "fake engine: CUDA_VISIBLE_DEVICES={Devices} SERVEURIA_MODELS_JSON={ModelsJson}",
            Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES"),
            Environment.GetEnvironmentVariable("SERVEURIA_MODELS_JSON"));

        var state = app.Services.GetRequiredService<EngineStateTracker>();
        var vramBytes = (ulong)FakeEnv.Int("FAKE_ENGINE_VRAM_MIB", 0) * 1024 * 1024;
        state.SetModels([new LoadedModel { Id = FakeLlmService.ModelId, VramBytes = vramBytes }]);
        state.SetGpus([new GpuUsage { Index = 0, VramUsedBytes = vramBytes }]);

        _ = Task.Run(async () =>
        {
            await Task.Delay(FakeEnv.Int("FAKE_ENGINE_STARTUP_DELAY_MS", 0));
            state.SetReady();
        });

        if (FakeEnv.Int("FAKE_ENGINE_CRASH_AFTER_MS", 0) is > 0 and var crashAfter)
        {
            _ = Task.Run(async () =>
            {
                await Task.Delay(crashAfter);
                Environment.Exit(3);
            });
        }
    });
