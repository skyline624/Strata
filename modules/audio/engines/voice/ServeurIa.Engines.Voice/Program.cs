using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Engine.Sdk;
using ServeurIa.Engines.Voice;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Audio;
using ServeurIa.Engines.Voice.Speakers;
using ServeurIa.Engines.Voice.Tts;

// Environment: SERVEURIA_MODELS_DIR, VOICE_ONNX_PROVIDER=cuda|cpu|auto, VOICE_NUM_THREADS, VOICE_FFMPEG_PATH and the VOICE_* model path overrides.
return await EngineHost.RunAsync(
    args,
    new EngineOptions
    {
        Module = "audio",
        Version = "0.1.0",
        Capabilities = ["transcribe", "diarize", "embed-voice", "synthesize", "clone-voice"],
    },
    builder => builder.Services
        .AddSingleton(Options.Create(VoiceOptions.FromEnvironment(Environment.GetEnvironmentVariable)))
        .AddSingleton<OnnxRuntimeSelector>()
        .AddSingleton<AudioLoader>()
        .AddSingleton<Transcriber>()
        .AddSingleton<VoiceEmbedder>()
        .AddSingleton<Diarizer>()
        .AddSingleton<KokoroSynthesizer>()
        .AddSingleton<F5Synthesizer>()
        .AddSingleton<Synthesizer>()
        .AddSingleton<EngineActivity>()
        .AddSingleton<VoiceStartup>(),
    app =>
    {
        app.MapGrpcService<VoiceAudioService>();
        var startup = app.Services.GetRequiredService<VoiceStartup>();
        _ = Task.Run(startup.Run);
    });
