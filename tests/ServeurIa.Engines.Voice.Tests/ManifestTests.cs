using ServeurIa.Core.Engines;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Engines.Voice.Tests;

public class ManifestTests
{
    [Fact]
    public void EngineYamlIsValidAndDeclaresEveryModelTheEngineLoads()
    {
        var result = ManifestLoader.LoadFile(Models.ManifestPath);

        Assert.True(result.IsValid, string.Join("; ", result.Errors));
        var manifest = result.Manifest!;
        Assert.Equal("audio", manifest.Module);
        Assert.Equal(RuntimeKind.Dotnet, manifest.Runtime.Kind);
        Assert.Contains("{socket}", manifest.Runtime.Command);
        Assert.Equal(new GpuRange(0, 1), manifest.Requirements.Gpus);
        Assert.Equal(
            ["3dspeaker-eres2net-base-sv-zh-cn-16k", "parakeet-tdt-0.6b-v3-int8", "pyannote-segmentation-3-0", "qwen3-tts-1.7b-base", "qwen3-tts-1.7b-base-tokenizer", "qwen3-tts-1.7b-customvoice", "qwen3-tts-1.7b-customvoice-tokenizer", "whisper-large-v3-turbo-attention-int8"],
            manifest.Models.Select(m => m.Id).Order());

        var options = new VoiceOptions();
        var declared = manifest.Models.SelectMany(m => m.Files.Select(f => $"{m.Id}/{f.Path}")).ToHashSet();
        foreach (var required in new[]
        {
            $"{options.ParakeetDir}/nemo128.onnx",
            $"{options.ParakeetDir}/encoder-model.int8.onnx",
            $"{options.ParakeetDir}/decoder_joint-model.int8.onnx",
            $"{options.ParakeetDir}/vocab.txt",
            options.SpeakerEmbeddingModel,
            options.SegmentationModel,
            "qwen3-tts-1.7b-customvoice/cuda_fp16/talker_cache.onnx.data",
            "qwen3-tts-1.7b-base/cuda_fp16/speaker_encoder.onnx",
            "qwen3-tts-1.7b-base/cuda_fp16/tok_encoder.onnx",
            "qwen3-tts-1.7b-base-tokenizer/tokenizer_config.json",
            "whisper-large-v3-turbo-attention-int8/turbo-decoder.int8.onnx",
        })
        {
            Assert.Contains(required, declared);
        }

        Assert.All(manifest.Models, m => Assert.Equal(m.Files.Count, m.Files.Select(f => f.Path).Distinct().Count()));
    }
}
