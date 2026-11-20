using System.Buffers.Binary;
using System.Text;
using Google.Protobuf;
using Grpc.Core;
using ServeurIa.Contracts.Model3d.V1;
using Model3dGrpc = ServeurIa.Contracts.Model3d.V1.Model3d;

namespace ServeurIa.FakeEngine;

/// <summary>
/// Deterministic Pixal3D. A call walks the stages of the real engine (<c>prepare</c> only for a single image, <c>FAKE_ENGINE_VIDEO_STEP_MS</c>
/// ms each; <c>swap</c> first when the pipeline changes since the last call), then writes a small valid GLB at <c>output_path</c> whose
/// <c>asset.extras.echo</c> holds the request it received as JSON. Seed 13 makes the call fail like a GPU out of memory; seed 14 stops
/// at the first stage until the call is cancelled.
/// </summary>
internal sealed class FakeModel3dService : Model3dGrpc.Model3dBase
{
    public const string OutOfMemory = "La carte graphique manque de mémoire pour cette demande : essayez la résolution 1024_cascade, moins de faces ou une texture plus petite.";

    private static readonly string[] Stages = ["prepare", "structure", "shape", "upscale", "shape_hr", "texture", "decode", "export"];

    private string _active = "single";

    public override async Task Generate(GenerateRequest request, IServerStreamWriter<GenerateEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        if (request.Seed == 13)
        {
            throw new RpcException(new Status(StatusCode.ResourceExhausted, OutOfMemory));
        }

        var delay = FakeEnv.Int("FAKE_ENGINE_VIDEO_STEP_MS", 20);
        var kind = request.Views.Count > 0 ? "mv" : "single";
        if (kind != _active)
        {
            _active = kind;
            await responseStream.WriteAsync(new GenerateEvent { Progress = new Progress { Done = 0, Total = 1, Stage = "swap" } }, ct);
            await Task.Delay(delay, ct);
        }

        var stages = kind == "mv" ? Stages[1..] : Stages;
        for (var i = 0; i < stages.Length; i++)
        {
            await responseStream.WriteAsync(new GenerateEvent { Progress = new Progress { Done = i, Total = stages.Length, Stage = stages[i] } }, ct);
            if (request.Seed == 14)
            {
                await Task.Delay(Timeout.Infinite, ct);
            }

            await Task.Delay(delay, ct);
        }

        await File.WriteAllBytesAsync(request.OutputPath, Glb(JsonFormatter.Default.Format(request)), ct);
        await responseStream.WriteAsync(new GenerateEvent { Result = new GenerateResult { OutputPath = request.OutputPath, StatsJson = "{\"fake\":true}" } }, ct);
    }

    // A GLB 2.0 the brain accepts: a JSON chunk with one mesh, and a 4-byte BIN chunk.
    private static byte[] Glb(string echo)
    {
        var json = Encoding.UTF8.GetBytes("{\"asset\":{\"version\":\"2.0\",\"extras\":{\"echo\":" + System.Text.Json.JsonSerializer.Serialize(echo) + "}},\"meshes\":[{}]}");
        var jsonLength = (json.Length + 3) / 4 * 4;
        var glb = new byte[12 + 8 + jsonLength + 8 + 4];
        BinaryPrimitives.WriteUInt32LittleEndian(glb, 0x46546c67);
        BinaryPrimitives.WriteUInt32LittleEndian(glb.AsSpan(4), 2);
        BinaryPrimitives.WriteUInt32LittleEndian(glb.AsSpan(8), (uint)glb.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(glb.AsSpan(12), (uint)jsonLength);
        BinaryPrimitives.WriteUInt32LittleEndian(glb.AsSpan(16), 0x4e4f534a);
        Array.Fill(glb, (byte)' ', 20, jsonLength);
        json.CopyTo(glb, 20);
        BinaryPrimitives.WriteUInt32LittleEndian(glb.AsSpan(20 + jsonLength), 4);
        BinaryPrimitives.WriteUInt32LittleEndian(glb.AsSpan(24 + jsonLength), 0x004e4942);
        return glb;
    }
}
