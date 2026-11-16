using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace ServeurIa.Engines.Voice.Asr;

/// <summary>
/// The three ONNX graphs of Parakeet TDT 0.6b v3 (int8): NeMo mel preprocessor (<c>nemo128.onnx</c>),
/// FastConformer encoder and TDT decoder-joint. Tensor names are read from the model metadata.
/// </summary>
public sealed class ParakeetSessions : IDisposable
{
    public const int HiddenDim = 1024;
    public const int StateDim = 640;
    private const int Mels = 128;

    private readonly InferenceSession _preprocessor;
    private readonly InferenceSession _encoder;
    private readonly InferenceSession _decoder;
    private readonly string[] _preIn, _preOut, _encIn, _encOut, _decIn, _decOut;

    public ParakeetSessions(string dir, SessionOptions options)
    {
        _preprocessor = new InferenceSession(Path.Combine(dir, "nemo128.onnx"), options);
        _encoder = new InferenceSession(Path.Combine(dir, "encoder-model.int8.onnx"), options);
        _decoder = new InferenceSession(Path.Combine(dir, "decoder_joint-model.int8.onnx"), options);
        (_preIn, _preOut) = Names(_preprocessor);
        (_encIn, _encOut) = Names(_encoder);
        (_decIn, _decOut) = Names(_decoder);
    }

    /// <summary>Mel features flattened as [1, 128, frames].</summary>
    public (float[] Features, long Frames) Mel(float[] samples)
    {
        using var results = _preprocessor.Run(
        [
            NamedOnnxValue.CreateFromTensor(_preIn[0], new DenseTensor<float>(samples, [1, samples.Length])),
            Length(_preprocessor, _preIn[1], samples.Length),
        ]);
        return (results.First(r => r.Name == _preOut[0]).AsTensor<float>().ToArray(), results.First(r => r.Name == _preOut[1]).AsTensor<long>()[0]);
    }

    /// <summary>Encoder output laid out as [1, hidden, frames].</summary>
    public (float[] Output, long Frames) Encode(float[] mel, long melFrames)
    {
        using var results = _encoder.Run(
        [
            NamedOnnxValue.CreateFromTensor(_encIn[0], new DenseTensor<float>(mel, [1, Mels, (int)melFrames])),
            Length(_encoder, _encIn[1], melFrames),
        ]);
        return (results.First(r => r.Name == _encOut[0]).AsTensor<float>().ToArray(), results.First(r => r.Name == _encOut[1]).AsTensor<long>()[0]);
    }

    /// <summary>One decoder-joint step: logits (vocab + durations) and the new prediction-network states.</summary>
    public (float[] Logits, float[] State1, float[] State2) DecodeStep(float[] frame, int previousToken, float[] state1, float[] state2)
    {
        int[] one = [1];
        using var results = _decoder.Run(
        [
            NamedOnnxValue.CreateFromTensor(_decIn[0], new DenseTensor<float>(frame, [1, HiddenDim, 1])),
            NamedOnnxValue.CreateFromTensor(_decIn[1], new DenseTensor<int>(new[] { previousToken }, [1, 1])),
            NamedOnnxValue.CreateFromTensor(_decIn[2], new DenseTensor<int>(one, [1])),
            NamedOnnxValue.CreateFromTensor(_decIn[3], new DenseTensor<float>(state1, [2, 1, StateDim])),
            NamedOnnxValue.CreateFromTensor(_decIn[4], new DenseTensor<float>(state2, [2, 1, StateDim])),
        ]);

        // Output 0 = token logits with the durations on the tail; the two states are the last two outputs.
        return (
            results.First(r => r.Name == _decOut[0]).AsTensor<float>().ToArray(),
            results.First(r => r.Name == _decOut[^2]).AsTensor<float>().ToArray(),
            results.First(r => r.Name == _decOut[^1]).AsTensor<float>().ToArray());
    }

    public void Dispose()
    {
        _preprocessor.Dispose();
        _encoder.Dispose();
        _decoder.Dispose();
    }

    private static (string[] In, string[] Out) Names(InferenceSession s) => ([.. s.InputMetadata.Keys], [.. s.OutputMetadata.Keys]);

    private static NamedOnnxValue Length(InferenceSession session, string name, long value) =>
        session.InputMetadata[name].ElementType == typeof(long)
            ? NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(new[] { value }, [1]))
            : NamedOnnxValue.CreateFromTensor(name, new DenseTensor<int>(new[] { (int)value }, [1]));
}
