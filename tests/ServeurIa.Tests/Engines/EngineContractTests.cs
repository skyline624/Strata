using System.Text.Json;
using Grpc.Core;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Contracts.Llm.V1;

namespace ServeurIa.Tests.Engines;

/// <summary>Contract tests: the real FakeEngine process, called over a Unix socket.</summary>
public sealed class EngineContractTests : IAsyncLifetime
{
    private FakeEngineProcess _engine = null!;

    public async Task InitializeAsync()
    {
        _engine = FakeEngineProcess.Start(new Dictionary<string, string> { ["FAKE_ENGINE_VRAM_MIB"] = "1024" });
        await _engine.WaitForStateAsync(EngineState.Ready);
    }

    public async Task DisposeAsync() => await _engine.DisposeAsync();

    private static ChatMessage User(string text) =>
        new() { Role = Role.User, Content = { new ContentPart { Text = text } } };

    private static async Task<List<GenerateChunk>> CollectAsync(AsyncServerStreamingCall<GenerateChunk> call)
    {
        var chunks = new List<GenerateChunk>();
        await foreach (var c in call.ResponseStream.ReadAllAsync())
        {
            chunks.Add(c);
        }

        return chunks;
    }

    [Fact]
    public async Task DescribeReportsIdentityAndLoadedModels()
    {
        var d = await _engine.Engine.DescribeAsync(new DescribeRequest());

        Assert.Equal("fake-1", d.Id);
        Assert.Equal("fake", d.Module);
        Assert.Equal("0.1.0", d.Version);
        Assert.Equal(["llm", "audio", "video", "image", "music", "3d"], d.Capabilities);
        var model = Assert.Single(d.Models);
        Assert.Equal("fake-llm", model.Id);
        Assert.Equal(1024UL * 1024 * 1024, model.VramBytes);
    }

    [Fact]
    public async Task HealthReportsReadyWithSimulatedVram()
    {
        var h = await _engine.Engine.HealthAsync(new HealthRequest());

        Assert.Equal(EngineState.Ready, h.State);
        var gpu = Assert.Single(h.Gpus);
        Assert.Equal(0u, gpu.Index);
        Assert.Equal(1024UL * 1024 * 1024, gpu.VramUsedBytes);
    }

    [Fact]
    public async Task GenerateEchoesLastUserMessageWordByWord()
    {
        var request = new GenerateRequest { Model = "fake-llm", Messages = { new ChatMessage { Role = Role.System, Content = { new ContentPart { Text = "be nice" } } }, User("hello brave world") } };

        var chunks = await CollectAsync(_engine.Llm.Generate(request));

        var text = chunks.Where(c => c.ChunkCase == GenerateChunk.ChunkOneofCase.TextDelta).Select(c => c.TextDelta).ToList();
        Assert.Equal(["echo:", " hello", " brave", " world"], text);
        var finish = chunks[^1].Finish;
        Assert.Equal(FinishReason.Stop, finish.Reason);
        Assert.Equal(5u, finish.Usage.PromptTokens);
        Assert.Equal(4u, finish.Usage.CompletionTokens);
    }

    [Fact]
    public async Task GenerateEmitsReasoningDeltaWhenEffortIsSet()
    {
        var request = new GenerateRequest { Messages = { User("hi") }, ReasoningEffort = "low" };

        var chunks = await CollectAsync(_engine.Llm.Generate(request));

        Assert.Equal(GenerateChunk.ChunkOneofCase.ReasoningDelta, chunks[0].ChunkCase);
        Assert.Equal(3u, chunks[^1].Finish.Usage.CompletionTokens); // reasoning + "echo:" + " hi"
    }

    [Fact]
    public async Task GenerateEmitsToolCallWhenTextAsksForAProvidedTool()
    {
        var request = new GenerateRequest
        {
            Messages = { User("please call:get_weather now") },
            Tools = { new Tool { Name = "get_weather", Description = "d", ParametersJson = "{}" } },
        };

        var chunks = await CollectAsync(_engine.Llm.Generate(request));

        var call = Assert.Single(chunks, c => c.ChunkCase == GenerateChunk.ChunkOneofCase.ToolCall).ToolCall;
        Assert.Equal("get_weather", call.Name);
        Assert.Equal(FinishReason.ToolCalls, chunks[^1].Finish.Reason);
    }

    [Fact]
    public async Task GenerateIgnoresToolRequestWhenNoToolsAreProvided()
    {
        var chunks = await CollectAsync(_engine.Llm.Generate(new GenerateRequest { Messages = { User("call:get_weather") } }));

        Assert.DoesNotContain(chunks, c => c.ChunkCase == GenerateChunk.ChunkOneofCase.ToolCall);
        Assert.Equal(FinishReason.Stop, chunks[^1].Finish.Reason);
    }

    [Fact]
    public async Task GenerateStopsAtMaxTokens()
    {
        var chunks = await CollectAsync(_engine.Llm.Generate(new GenerateRequest { Messages = { User("a b c d e") }, MaxTokens = 2 }));

        Assert.Equal(FinishReason.Length, chunks[^1].Finish.Reason);
        Assert.Equal(2u, chunks[^1].Finish.Usage.CompletionTokens);
    }

    [Fact]
    public async Task CountTokensCountsWords()
    {
        var reply = await _engine.Llm.CountTokensAsync(new CountTokensRequest { Messages = { User("one two three"), User("four") } });

        Assert.Equal(4u, reply.Tokens);
    }

    [Fact]
    public async Task ListModelsReturnsTheFakeModel()
    {
        var reply = await _engine.Llm.ListModelsAsync(new ListModelsRequest());

        Assert.Equal("fake-llm", Assert.Single(reply.Models).Id);
    }

    [Fact]
    public async Task TranscribeStreamsProgressThenTranscript()
    {
        using var call = _engine.Audio.Transcribe(new TranscribeRequest { Audio = new AudioInput { Path = "x.wav" }, WordTimestamps = true });
        var events = new List<TranscribeEvent>();
        await foreach (var e in call.ResponseStream.ReadAllAsync())
        {
            events.Add(e);
        }

        Assert.Equal(3, events.Count);
        Assert.All(events.Take(2), e => Assert.Equal(TranscribeEvent.EventOneofCase.Progress, e.EventCase));
        var t = events[2].Result;
        Assert.Equal("hello world", t.Text);
        Assert.Equal(2, t.Words.Count);
        Assert.Equal("world", t.Words[1].Text);
        Assert.Equal(0.5, t.Words[1].Start);
    }

    [Fact]
    public async Task DiarizeReturnsTwoSpeakersWithFourFloatVectors()
    {
        using var call = _engine.Audio.Diarize(new DiarizeRequest { Audio = new AudioInput { Path = "x.wav" } });
        var events = new List<DiarizeEvent>();
        await foreach (var e in call.ResponseStream.ReadAllAsync())
        {
            events.Add(e);
        }

        var result = events[^1].Result;
        Assert.Equal(2, result.Speakers.Count);
        Assert.All(result.Speakers, s => Assert.Equal(4, s.Vector.Count));
        Assert.Equal(2, result.Turns.Count);
    }

    [Fact]
    public async Task EmbedVoiceReturnsFourFloats()
    {
        var reply = await _engine.Audio.EmbedVoiceAsync(new EmbedVoiceRequest { Audio = new AudioInput { PcmF32Le = Google.Protobuf.ByteString.CopyFrom(new byte[16]), SampleRate = 16000, Channels = 1 } });

        Assert.Equal(4, reply.Vector.Count);
    }

    [Fact]
    public async Task SynthesizeStreamsThreeChunksTheLastOneFinal()
    {
        using var call = _engine.Audio.Synthesize(new SynthesizeRequest { Text = "hi", SampleRate = 16000 });
        var chunks = new List<AudioChunk>();
        await foreach (var c in call.ResponseStream.ReadAllAsync())
        {
            chunks.Add(c);
        }

        Assert.Equal([false, false, true], chunks.Select(c => c.Final));
        Assert.All(chunks, c => Assert.Equal(16000u, c.SampleRate));
        Assert.All(chunks, c => Assert.Equal(3200, c.PcmS16Le.Length));
    }

    [Fact]
    public async Task ListVoicesReturnsOneVoice()
    {
        var reply = await _engine.Audio.ListVoicesAsync(new ListVoicesRequest());

        Assert.Equal("fake-voice", Assert.Single(reply.Voices).Id);
    }

    [Fact]
    public void LogsOneJsonObjectPerLineOnStdout()
    {
        Assert.NotEmpty(_engine.StdoutLines);
        foreach (var line in _engine.StdoutLines)
        {
            using var doc = JsonDocument.Parse(line);
            Assert.True(doc.RootElement.TryGetProperty("ts", out _));
            Assert.True(doc.RootElement.TryGetProperty("level", out _));
            Assert.True(doc.RootElement.TryGetProperty("msg", out _));
        }
    }

    [Fact]
    public async Task CancellingGenerateStopsTheEngineWork()
    {
        await using var slow = FakeEngineProcess.Start(new Dictionary<string, string> { ["FAKE_ENGINE_TOKEN_DELAY_MS"] = "20" });
        await slow.WaitForStateAsync(EngineState.Ready);
        var text = string.Join(' ', Enumerable.Repeat("word", 2000));
        using var cts = new CancellationTokenSource();
        using var call = slow.Llm.Generate(new GenerateRequest { Messages = { User(text) } }, cancellationToken: cts.Token);

        Assert.True(await call.ResponseStream.MoveNext(cts.Token));
        await cts.CancelAsync();

        await Assert.ThrowsAsync<RpcException>(async () =>
        {
            while (await call.ResponseStream.MoveNext(CancellationToken.None))
            {
            }
        });
        var deadline = DateTime.UtcNow.AddSeconds(10);
        HealthReport health;
        do
        {
            await Task.Delay(50);
            health = await slow.Engine.HealthAsync(new HealthRequest());
        }
        while (health.Message != "generations-cancelled=1" && DateTime.UtcNow < deadline);
        Assert.Equal("generations-cancelled=1", health.Message);
    }

    [Fact]
    public async Task StartingStateLastsTheConfiguredDelay()
    {
        await using var slow = FakeEngineProcess.Start(new Dictionary<string, string> { ["FAKE_ENGINE_STARTUP_DELAY_MS"] = "1500" });

        var starting = await slow.WaitForStateAsync(EngineState.Starting);
        var ready = await slow.WaitForStateAsync(EngineState.Ready);

        Assert.Equal(EngineState.Starting, starting.State);
        Assert.Equal(EngineState.Ready, ready.State);
    }

    [Fact]
    public async Task ShutdownRepliesThenTheProcessExitsCleanly()
    {
        await using var engine = FakeEngineProcess.Start();
        await engine.WaitForStateAsync(EngineState.Ready);

        await engine.Engine.ShutdownAsync(new ShutdownRequest { GraceSeconds = 5 });

        Assert.True(await engine.WaitForExitAsync(TimeSpan.FromSeconds(15)));
        Assert.Equal(0, engine.Process.ExitCode);
    }

    [Fact]
    public async Task CrashAfterDelayExitsWithCode3()
    {
        await using var engine = FakeEngineProcess.Start(new Dictionary<string, string> { ["FAKE_ENGINE_CRASH_AFTER_MS"] = "800" });

        Assert.True(await engine.WaitForExitAsync(TimeSpan.FromSeconds(15)));
        Assert.Equal(3, engine.Process.ExitCode);
    }

    [Fact]
    public async Task MissingSocketArgumentExitsWithCode2()
    {
        await using var engine = FakeEngineProcess.Start(withSocketArg: false);

        Assert.True(await engine.WaitForExitAsync(TimeSpan.FromSeconds(15)));
        Assert.Equal(2, engine.Process.ExitCode);
    }

    [Fact]
    public async Task StaleSocketFileIsReplacedAtStartup()
    {
        var socket = Path.Combine(Path.GetTempPath(), $"fs{Guid.NewGuid():N}"[..14] + ".sock");
        await File.WriteAllTextAsync(socket, "stale");

        await using var engine = FakeEngineProcess.Start(socket: socket);

        var health = await engine.WaitForStateAsync(EngineState.Ready);
        Assert.Equal(EngineState.Ready, health.State);
    }
}
