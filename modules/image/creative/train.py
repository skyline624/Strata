import csv
import json
from pathlib import Path
import subprocess
import sys


def train(work, models, steps):
    dataset = json.loads((work / "dataset.json").read_text(encoding="utf-8"))
    with (work / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "prompt"])
        writer.writeheader()
        writer.writerows(dataset)
    parts = lambda name: [str(p) for p in sorted((models / name).glob("*.safetensors"))]
    dit, encoder, vae = parts("transformer"), parts("text_encoder"), parts("vae")
    if not dit or not encoder or len(vae) != 1:
        raise ValueError("Les poids Qwen-Image sont incomplets.")
    base = [sys.executable, str(Path(__file__).with_name("entrainement_qwen_image.py")), "--lora_base_model", "dit",
            "--lora_target_modules", "", "--lora_rank", "8", "--remove_prefix_in_ckpt", "pipe.dit.",
            "--use_gradient_checkpointing", "--processor_path", str(models / "processor")]
    cache, output = work / "cache", work / "sortie"
    subprocess.run(base + ["--task", "sft:data_process", "--dataset_base_path", str(work),
        "--dataset_metadata_path", str(work / "metadata.csv"), "--data_file_keys", "image", "--max_pixels", "262144",
        "--model_paths", json.dumps([encoder, vae[0]]), "--output_path", str(cache)], check=True)
    repeat = (steps + len(dataset) - 1) // len(dataset)
    subprocess.run(base + ["--task", "sft:train", "--dataset_base_path", str(cache), "--dataset_repeat", str(repeat),
        "--num_epochs", "1", "--model_paths", json.dumps([dit]), "--learning_rate", "0.0001",
        "--save_steps", str(repeat * len(dataset)), "--find_unused_parameters", "--output_path", str(output)], check=True)
    checkpoints = list(output.glob("*.safetensors"))
    if len(checkpoints) != 1:
        raise ValueError("Checkpoint final introuvable ou ambigu.")
    checkpoints[0].rename(work / "checkpoint.safetensors")


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
