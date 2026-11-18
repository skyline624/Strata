"""Run the pinned Qwen3-TTS graphs. Standard input and output carry JSON lines."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from qwen_inference import Pipeline
from qwen_precision import repair_fp16


class Qwen(Pipeline):
    def __init__(self, model_dir, config_dir, provider, threads):
        self.provider = provider
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime does not provide {provider}")
        self._cfg = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
        self._tok = AutoTokenizer.from_pretrained(config_dir, local_files_only=True, trust_remote_code=False, use_fast=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        if provider == "CPUExecutionProvider":
            # LayerNorm fusion on these FP16 graphs can invalidate the CPU precision casts.
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        for name in ("text_embed", "codec_embed", "code_predictor", "residual_embed", "tok_decoder",
                     "tok_encoder", "speaker_encoder", "talker_cache"):
            graph = model_dir / f"{name}.onnx"
            if provider == "CUDAExecutionProvider" and name in ("talker_cache", "code_predictor"):
                graph = repair_fp16(graph)
            session = ort.InferenceSession(str(graph), options, providers=[provider]) if graph.is_file() else None
            if session is not None and session.get_providers()[0] != provider:
                raise RuntimeError(f"{graph.name} could not initialize {provider}")
            setattr(self, name, session)
        inputs = self.talker_cache.get_inputs()
        self._past_names = [item.name for item in inputs][3:]
        dtypes = {"tensor(float16)": np.float16, "tensor(float)": np.float32, "tensor(int64)": np.int64}
        self._input_dtypes = {item.name: dtypes[item.type] for item in inputs}
        self._outputs = [item.name for item in self.talker_cache.get_outputs()]
        hidden_type = self.code_predictor.get_inputs()[0].type
        self._predictor_dtype = np.float16 if hidden_type == "tensor(float16)" else np.float32

    def predict_residual(self, talker_hidden, codec_ids):
        return self.code_predictor.run(None, {
            "talker_hidden": np.asarray(talker_hidden, dtype=self._predictor_dtype),
            "codec_ids": np.asarray(codec_ids, dtype=np.int64),
        })[0]

    def talker_cache_step(self, inputs_embeds, position_ids, attention_mask, past):
        feed = {"inputs_embeds": inputs_embeds, "position_ids": position_ids, "attention_mask": attention_mask}
        feed.update(zip(self._past_names, past, strict=True))
        feed = {name: np.ascontiguousarray(value, dtype=self._input_dtypes[name]) if isinstance(value, np.ndarray)
                else value for name, value in feed.items()}
        if self.provider == "CPUExecutionProvider":
            logits, hidden, *cache = self.talker_cache.run(None, feed)
            return logits, hidden, cache
        binding = self.talker_cache.io_binding()
        for name, value in feed.items():
            if isinstance(value, np.ndarray):
                binding.bind_cpu_input(name, value)
            else:
                binding.bind_ortvalue_input(name, value)
        for index, output in enumerate(self._outputs):
            binding.bind_output(output, "cpu" if index < 2 else "cuda")
        self.talker_cache.run_with_iobinding(binding)
        logits, hidden, *cache = binding.get_outputs()
        return logits.numpy(), hidden.numpy(), cache

    @staticmethod
    def _load_ref_wav(pcm):
        return np.frombuffer(base64.b64decode(pcm, validate=True), dtype="<i2").astype(np.float32) / 32768.0


def synthesize(model, request, ffmpeg):
    codes = model.generate(request["text"], language=request["language"], speaker=request.get("voice"),
                           ref_audio=request.get("reference"), ref_text=request.get("referenceText"),
                           max_new_tokens=512, verbose=False)
    if not 0 < len(codes) < 512:
        raise RuntimeError("Qwen3-TTS produced empty or incomplete audio")
    samples = model.decode_chunked(codes[None]).reshape(-1)
    if not np.isfinite(samples).all():
        raise RuntimeError("Qwen3-TTS produced invalid PCM")
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    speed = request["speed"]
    if speed != 1:
        filters = []
        while speed < 0.5:
            filters.append("atempo=0.5")
            speed *= 2
        while speed > 2:
            filters.append("atempo=2")
            speed /= 2
        filters.append(f"atempo={speed}")
        pcm = subprocess.run([ffmpeg, "-v", "error", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                              "-af", ",".join(filters), "-f", "s16le", "pipe:1"],
                             input=pcm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30).stdout
        if not pcm:
            raise RuntimeError("Qwen3-TTS produced empty resampled audio")
    return base64.b64encode(pcm).decode("ascii")


def main():
    root, model_id, device, threads, ffmpeg = sys.argv[1:]
    os.environ["HF_HUB_OFFLINE"] = "1"
    model_dir = Path(root) / model_id
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    model = Qwen(model_dir / "cuda_fp16", Path(root) / f"{model_id}-tokenizer", provider, int(threads))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            reply = {"pcm": synthesize(model, request, ffmpeg)}
        except Exception as exc:
            print(f"Qwen3-TTS inference failed ({type(exc).__name__})", file=sys.stderr, flush=True)
            reply = {"error": "Qwen3-TTS could not synthesize this request"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
