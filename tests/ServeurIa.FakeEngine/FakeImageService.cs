using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Grpc.Core;
using ServeurIa.Contracts.Image.V1;
using ImageGrpc = ServeurIa.Contracts.Image.V1.Image;

namespace ServeurIa.FakeEngine;

/// <summary>
/// Deterministic image engine. A call walks <c>steps</c> denoising steps per image (default 4, <c>FAKE_ENGINE_VIDEO_STEP_MS</c> ms each,
/// counted over the whole batch like the real engine), then decodes the images one after the other: each one is a small valid
/// PNG written to the output folder (with a <c>tEXt</c> chunk named <c>echo</c> that holds the request it received and the image's
/// seed, so no two images have the same bytes), announced with an <c>image</c> event. Image i uses seed + i. A prompt starting with
/// FAIL makes the call fail; a prompt starting with HOLD stops after the first image until the call is cancelled.
/// Cancelling the call stops it between two steps.
/// </summary>
internal sealed class FakeImageService : ImageGrpc.ImageBase
{
    public const string ModelId = "fake-image";

    // A valid 1x1 PNG (signature, IHDR, IDAT, IEND).
    private static readonly byte[] Base = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==");

    public override async Task Generate(ImageRequest request, IServerStreamWriter<ImageEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        if (request.Prompt.StartsWith("FAIL", StringComparison.Ordinal))
        {
            throw new RpcException(new Status(StatusCode.Internal, "fake image engine: out of memory"));
        }

        var steps = request.Steps == 0 ? 4 : (int)request.Steps;
        var count = request.Count == 0 ? 1 : (int)request.Count;
        var total = steps * count;
        var delay = FakeEnv.Int("FAKE_ENGINE_VIDEO_STEP_MS", 20);
        var seed = request.HasSeed ? request.Seed : 42UL;
        await responseStream.WriteAsync(new ImageEvent { Progress = new Progress { Done = 1, Total = 1, Stage = "encode" } }, ct);
        for (var i = 1; i <= total; i++)
        {
            await Task.Delay(delay, ct);
            await responseStream.WriteAsync(new ImageEvent { Progress = new Progress { Done = i, Total = total, Stage = "denoise" } }, ct);
        }

        var result = new ImageResult { MetricsJson = "{\"steps\":" + steps + "}" };
        for (var index = 0; index < count; index++)
        {
            await responseStream.WriteAsync(new ImageEvent { Progress = new Progress { Done = index + 1, Total = count, Stage = "decode" } }, ct);
            var image = new GeneratedImage
            {
                Path = Path.Combine(request.OutputDir, $"image-{index + 1:00}-seed{seed + (ulong)index}.png"),
                Width = request.Width == 0 ? 1024 : request.Width,
                Height = request.Height == 0 ? 1024 : request.Height,
                Seed = seed + (ulong)index,
            };
            await File.WriteAllBytesAsync(image.Path, Png(request, index, image.Seed), ct);
            result.Images.Add(image);
            await responseStream.WriteAsync(new ImageEvent { Image = image }, ct);
            if (index == 0 && request.Prompt.StartsWith("HOLD", StringComparison.Ordinal))
            {
                await Task.Delay(Timeout.Infinite, ct);
            }
        }

        await responseStream.WriteAsync(new ImageEvent { Result = result }, ct);
    }

    public override Task<ListImageModelsReply> ListModels(ListImageModelsRequest request, ServerCallContext context)
    {
        var reply = new ListImageModelsReply();
        reply.Models.Add(new ImageModelInfo { Id = ModelId, ImageToImage = true, Loras = true, MaxCount = 4 });
        return Task.FromResult(reply);
    }

    private static byte[] Png(ImageRequest request, int index, ulong seed)
    {
        var echo = JsonSerializer.Serialize(new
        {
            model = request.Model,
            prompt = request.Prompt,
            negative_prompt = request.NegativePrompt,
            references = request.References.Select(r => new { r.Path, r.Role }),
            strength = request.Strength,
            width = request.Width,
            height = request.Height,
            steps = request.Steps,
            guidance = request.HasGuidance ? request.Guidance : (float?)null,
            count = request.Count,
            loras = request.Loras.Select(l => new { l.Path, l.Weight }),
            index,
            seed,
        });
        var data = Encoding.UTF8.GetBytes("echo\0" + echo);
        var chunk = new byte[12 + data.Length];
        BinaryPrimitives.WriteInt32BigEndian(chunk, data.Length);
        "tEXt"u8.CopyTo(chunk.AsSpan(4));
        data.CopyTo(chunk.AsSpan(8));
        BinaryPrimitives.WriteUInt32BigEndian(chunk.AsSpan(8 + data.Length), Crc32(chunk.AsSpan(4, 4 + data.Length)));
        // After the signature (8 bytes) and IHDR (25 bytes).
        const int AfterHeader = 33;
        return [.. Base.AsSpan(0, AfterHeader), .. chunk, .. Base.AsSpan(AfterHeader)];
    }

    private static uint Crc32(ReadOnlySpan<byte> bytes)
    {
        var crc = 0xFFFFFFFFu;
        foreach (var b in bytes)
        {
            crc ^= b;
            for (var k = 0; k < 8; k++)
            {
                crc = (crc & 1) != 0 ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
            }
        }

        return ~crc;
    }
}
