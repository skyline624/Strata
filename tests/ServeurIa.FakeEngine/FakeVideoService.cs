using System.Text;
using System.Text.Json;
using Grpc.Core;
using ServeurIa.Contracts.Video.V1;
using VideoGrpc = ServeurIa.Contracts.Video.V1.Video;

namespace ServeurIa.FakeEngine;

/// <summary>
/// Deterministic video engine. Each call walks <c>steps</c> denoising steps (default 4, <c>FAKE_ENGINE_VIDEO_STEP_MS</c> ms each),
/// then writes <c>fixture.mp4</c> followed by a <c>free</c> box holding what it received, so a test can read the request back from
/// the produced file (and two requests never make the same bytes). A prompt starting with FAIL makes the call fail.
/// Cancelling the call stops it between two steps.
/// </summary>
internal sealed class FakeVideoService : VideoGrpc.VideoBase
{
    public const string ModelId = "fake-video";

    public override async Task Generate(VideoRequest request, IServerStreamWriter<VideoEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        if (request.Prompt.StartsWith("FAIL", StringComparison.Ordinal))
        {
            throw new RpcException(new Status(StatusCode.Internal, "fake video engine: out of memory"));
        }

        var steps = request.Steps == 0 ? 4 : (int)request.Steps;
        var delay = FakeEnv.Int("FAKE_ENGINE_VIDEO_STEP_MS", 20);
        await responseStream.WriteAsync(new VideoEvent { Progress = new Progress { Done = 1, Total = 1, Stage = "encode" } }, ct);
        for (var i = 1; i <= steps; i++)
        {
            await Task.Delay(delay, ct);
            await responseStream.WriteAsync(new VideoEvent { Progress = new Progress { Done = i, Total = steps, Stage = "denoise" } }, ct);
        }

        await responseStream.WriteAsync(new VideoEvent { Progress = new Progress { Done = 1, Total = 1, Stage = "mux" } }, ct);

        var seed = request.HasSeed ? request.Seed : 42UL;
        var echo = JsonSerializer.Serialize(new
        {
            model = request.Model,
            mode = request.Mode.ToString(),
            prompt = request.Prompt,
            negative_prompt = request.NegativePrompt,
            first_frame_path = request.FirstFramePath,
            last_frame_path = request.LastFramePath,
            references = request.References.Select(r => new { r.Path, r.Role }),
            audio_path = request.AudioPath,
            continue_from_path = request.ContinueFromPath,
            loras = request.Loras.Select(l => new { l.Path, l.Weight }),
            seed,
        });
        var fixture = await File.ReadAllBytesAsync(Path.Combine(AppContext.BaseDirectory, "fixture.mp4"), ct);
        var payload = Encoding.UTF8.GetBytes(echo);
        await using (var output = File.Create(request.OutputPath))
        {
            await output.WriteAsync(fixture, ct);
            // An MP4 "free" box (size, type, payload) is skipped by every reader.
            var size = 8 + payload.Length;
            var header = new byte[8];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(header, size);
            "free"u8.CopyTo(header.AsSpan(4));
            await output.WriteAsync(header, ct);
            await output.WriteAsync(payload, ct);
        }

        await responseStream.WriteAsync(
            new VideoEvent
            {
                Result = new VideoResult
                {
                    OutputPath = request.OutputPath,
                    Width = request.Width == 0 ? 96 : request.Width,
                    Height = request.Height == 0 ? 64 : request.Height,
                    Frames = request.Frames == 0 ? 9 : request.Frames,
                    Fps = request.Fps == 0 ? 8 : request.Fps,
                    Seed = seed,
                    DurationSeconds = 1,
                    MetricsJson = "{\"steps\":" + steps + "}",
                },
            },
            ct);
    }

    public override Task<ListVideoModelsReply> ListModels(ListVideoModelsRequest request, ServerCallContext context)
    {
        var info = new VideoModelInfo { Id = ModelId, FrameGrid = "8n+1", DefaultFps = 24, Turbo = false, Loras = true };
        info.Modes.AddRange([VideoMode.Text, VideoMode.Frames, VideoMode.References, VideoMode.Continuation]);
        var reply = new ListVideoModelsReply();
        reply.Models.Add(info);
        return Task.FromResult(reply);
    }
}
