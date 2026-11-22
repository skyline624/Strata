"""Prépare les exemples vidéo puis entraîne un adaptateur avec le moteur sélectionné."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageOps
from serveur_ia_video import catalog


def train(work, model, steps):
    rows = json.loads((work / "dataset.json").read_text(encoding="utf-8"))
    h3 = model.name == "minimax-h3"
    if not h3 and model.name != "ltx-2.5":
        raise ValueError("Modèle vidéo inconnu")
    if h3:
        support = model.parent / catalog.H3_SUPPORT_MODEL
        weights = [model.parent / file.model / file.path for file in (
            catalog.H3_TEXT_ENCODER, catalog.H3_DIT_FL2VA, catalog.H3_VIDEO_VAE, catalog.H3_AUDIO_VAE)]
        targets = "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2"
        options = ["--processor_path", str(support / catalog.H3_PROCESSOR_DIR), "--extra_inputs", "input_audio", "--audio_loss_weight", "0"]
        family = "h3"
    else:
        weights = [model.parent / file.model / file.path for file in (
            catalog.LTX_TEXT_ENCODER, catalog.LTX_DIT, catalog.LTX_VIDEO_VAE, catalog.LTX_AUDIO_VAE, catalog.LTX_POST_MODULES)]
        targets = ",".join(f"attn{layer}.{part}" for layer in (1, 2) for part in ("to_q", "to_k", "to_v", "to_out.0"))
        options = ["--tokenizer_path", str((model.parent / catalog.LTX_TOKENIZER.model / catalog.LTX_TOKENIZER.path).parent)]
        family = "ltx"

    encoder, dit = weights[:2]
    for path in weights:
        if not path.is_file():
            raise FileNotFoundError(path)
    with (work / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["video", "input_audio", "prompt"] if h3 else ["video", "prompt"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            if h3:
                media = work / f"{index:04d}.mp4"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-i", row["image"], "-f", "lavfi",
                                "-i", "anullsrc=r=48000:cl=stereo", "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512,fps=24",
                                "-frames:v", "5", "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "12", "-c:a", "aac", str(media)], check=True)
                writer.writerow(dict(video=media.name, input_audio=media.name, prompt=row["prompt"]))
            else:
                media = work / f"{index:04d}.png"
                with Image.open(row["image"]) as source:
                    ImageOps.fit(source.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS).save(media)
                writer.writerow(dict(video=media.name, prompt=row["prompt"]))
    base = [str(Path(__file__).with_name(f"lanceur_entrainement_{family}.py")), "--lora_base_model", "dit",
            "--lora_target_modules", targets, "--lora_rank", "8", "--remove_prefix_in_ckpt", "pipe.dit.",
            "--use_gradient_checkpointing", "--height", "512", "--width", "512", "--num_frames", "5" if h3 else "1",
            "--data_file_keys", "video,input_audio" if h3 else "video", *options]
    cache = work / "cache"
    # Plusieurs cartes réservées : l'entraînement passe sous torchrun, un processus par carte (les lanceurs gardent à chacun
    # sa carte). Le calcul des caches reste sur la première carte, en un seul processus.
    cartes = [c for c in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if c.strip()]
    lancement = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(len(cartes))] if len(cartes) > 1 else [sys.executable]
    une_carte = {**os.environ, "CUDA_VISIBLE_DEVICES": cartes[0]} if len(cartes) > 1 else None
    subprocess.run([sys.executable] + base + ["--task", "sft:data_process", "--dataset_base_path", str(work), "--dataset_metadata_path",
                           str(work / "metadata.csv"), "--model_paths", json.dumps(list(map(str, weights))),
                           "--offload_models", f"{encoder},{dit}", "--output_path", str(cache)], check=True, env=une_carte)
    repeat = (steps + len(rows) - 1) // len(rows)
    output = work / "sortie"
    subprocess.run(lancement + base + ["--task", "sft:train", "--dataset_base_path", str(cache), "--dataset_repeat", str(repeat),
                           "--num_epochs", "1", "--model_paths", json.dumps([str(dit)]), "--learning_rate", "0.0001",
                           "--save_steps", str(repeat * len(rows)), "--use_gradient_checkpointing_offload",
                           "--find_unused_parameters", "--output_path", str(output)], check=True)
    checkpoint, = output.glob("*.safetensors")
    checkpoint.rename(work / "checkpoint.safetensors")


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
