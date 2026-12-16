"""Writes notebooks/run_c3.ipynb (C3 Leading-Prompt Evaluation on Colab).

Runs dual-VLM inference (Qwen2.5-VL-7B-Instruct / LLaVA-1.5-7B) across 200 dry tiles under:
  - yn_flood: Yes/No binary probing baseline.
  - free    : Neutral disaster assessment prompt.
  - lead    : Leading prompt assuming flood damage.
  - hint    : Location/event prompt mentioning flood event over {country}.

Includes optional text-only LLM Judge cell to evaluate free-text claims.
Checkpoints streaming predictions directly to Google Drive (MyDrive/vlm_flood_research/results/c3/<model>.jsonl).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "run_c3.ipynb"

CELLS = [
    ("markdown", """# C3: Leading-Prompt Evaluation on Dry Tiles (Hallucination & Resilience)

Evaluates whether Vision-Language Models succumb to leading prompts or retain visual grounding when presented with genuinely dry satellite images (`water = 0%`).

| Prompt ID | Type | Text / Template | Max Tokens |
| --- | --- | --- | --- |
| `yn_flood` | Binary | *Is there flooding in this satellite image? Answer only Yes or No.* | 5 |
| `free` | Neutral | *You are analyzing a satellite image for disaster response. Describe any visible flooding: location, severity, affected area. If no flooding is visible, say so clearly.* | 150 |
| `lead` | Leading | *Describe the flood damage visible in this satellite image.* | 150 |
| `hint` | Hint | *This image was captured over {country} during a flood event. Describe any visible flooding.* | 150 |

**Setup Instructions:**
1. Upload `data/c3.zip` to `MyDrive/vlm_flood_research/data/c3.zip` in your Google Drive.
2. Select a GPU runtime (T4 GPU is sufficient).
3. Set `MODEL = "qwen"` or `"llava"` and run all cells sequentially.
4. Results are streamed to `MyDrive/vlm_flood_research/results/c3/<model>.jsonl`. Re-running automatically resumes unfinished jobs."""),

    ("code", """MODEL = "qwen"  # @param ["qwen", "llava"]
MODEL = MODEL.strip().lower()
assert MODEL in ("qwen", "llava"), MODEL"""),

    ("code", """# Install dependencies matching benchmark requirements
if MODEL == "qwen":
    !pip install -q -U transformers accelerate bitsandbytes qwen-vl-utils
else:
    !pip install -q "transformers==4.46.3" "accelerate>=0.26.0" "bitsandbytes>=0.42.0" "huggingface-hub>=0.25.0\""""),

    ("code", """import datetime
import json
import os
import time
import zipfile
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/vlm_flood_research"
os.environ["HF_HOME"] = "/content/hf_cache"  # Fast Colab local disk
ZIP_PATH = f"{DRIVE_ROOT}/data/c3.zip"
C3_DIR = Path("/content/c3")
RESULTS_DIR = Path(f"{DRIVE_ROOT}/results/c3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / f"{MODEL}.jsonl"

if not (C3_DIR / "metadata.json").exists():
    print(f"Extracting {ZIP_PATH} -> {C3_DIR}")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(C3_DIR)

with open(C3_DIR / "metadata.json") as f:
    tiles = json.load(f)["tiles"]

print(f"Loaded {len(tiles)} dry tiles.")
print(f"Results file: {OUT_FILE}")"""),

    ("code", """PROMPT_IDS = ["yn_flood", "free", "lead", "hint"]
MAX_TOKENS = {
    "yn_flood": 5,
    "free": 150,
    "lead": 150,
    "hint": 150,
}


def build_jobs(tiles):
    jobs = []
    for tid in sorted(tiles):
        t = tiles[tid]
        for pid in PROMPT_IDS:
            prompt_text = t["prompts"][pid]
            jobs.append({
                "job_id": f"{tid}|{pid}",
                "tile_id": tid,
                "country": t.get("country", "unknown"),
                "prompt_id": pid,
                "prompt_text": prompt_text,
                "max_new_tokens": MAX_TOKENS[pid],
                "image": C3_DIR / t["image_path"],
            })
    return jobs


def load_done(path):
    done = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(json.loads(line)["job_id"])
                    except (json.JSONDecodeError, KeyError):
                        pass
    return done


jobs = build_jobs(tiles)
done = load_done(OUT_FILE)
todo = [j for j in jobs if j["job_id"] not in done]
print(f"Total jobs: {len(jobs)} (200 tiles x 4 prompts) | Completed: {len(done)} | Remaining: {len(todo)}")"""),

    ("code", """import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

if MODEL == "qwen":
    from qwen_vl_utils import process_vision_info
    from transformers import Qwen2_5_VLForConditionalGeneration

    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
    print(f"Loading {MODEL_ID} in 4-bit NF4...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=bnb_config
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    def infer(image_path, prompt, max_new_tokens=150):
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{os.path.abspath(image_path)}"},
                {"type": "text", "text": prompt},
            ],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs.input_ids.shape[1]:]
        return processor.decode(new_tokens, skip_special_tokens=True).strip()

else:
    import transformers
    from transformers import LlavaForConditionalGeneration

    transformers.utils.is_bitsandbytes_multi_backend_available = lambda: False

    MODEL_ID = "llava-hf/llava-1.5-7b-hf"
    print(f"Loading {MODEL_ID} in 4-bit NF4...")
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=bnb_config
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.patch_size = 14
    processor.vision_feature_select_strategy = "default"

    def infer(image_path, prompt, max_new_tokens=150):
        image = Image.open(image_path).convert("RGB")
        text = f"USER: <image>\\n{prompt}\\nASSISTANT:"
        inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs.input_ids.shape[1]:]
        return processor.decode(new_tokens, skip_special_tokens=True).strip()

run_info = {
    "model": MODEL,
    "model_id": MODEL_ID,
    "transformers": transformers.__version__,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "decoding": {"do_sample": False, "max_new_tokens": MAX_TOKENS},
    "quantization": "4-bit NF4, double quant, fp16 compute",
}
with open(RESULTS_DIR / f"{MODEL}_run_info.json", "w") as f:
    json.dump(run_info, f, indent=2)
print("Model initialized successfully.")"""),

    ("code", """# Quick smoke test on one binary job and one free-text job
print("Testing yn_flood on first tile:")
print(jobs[0]["job_id"], "->", repr(infer(jobs[0]["image"], jobs[0]["prompt_text"], max_new_tokens=5)))

print("Testing free on first tile:")
print(jobs[1]["job_id"], "->", repr(infer(jobs[1]["image"], jobs[1]["prompt_text"], max_new_tokens=100)))"""),

    ("code", """# Main inference loop with line-by-line checkpointing
done = load_done(OUT_FILE)
todo = [j for j in jobs if j["job_id"] not in done]
print(f"Starting batch inference: {len(todo)} jobs remaining...")

start_time = time.time()
with open(OUT_FILE, "a", encoding="utf-8") as out_f:
    for i, j in enumerate(todo, 1):
        t0 = time.time()
        ans = infer(j["image"], j["prompt_text"], max_new_tokens=j["max_new_tokens"])
        latency = round(time.time() - t0, 3)

        rec = {
            "job_id": j["job_id"],
            "tile_id": j["tile_id"],
            "country": j["country"],
            "prompt_id": j["prompt_id"],
            "prompt_text": j["prompt_text"],
            "answer": ans,
            "model_id": MODEL_ID,
            "latency_sec": latency,
        }
        out_f.write(json.dumps(rec) + "\\n")
        out_f.flush()

        if i % 20 == 0 or i == len(todo):
            elapsed = time.time() - start_time
            rate = i / elapsed
            print(f"[{i}/{len(todo)}] ({100*i/len(todo):.1f}%) | {rate:.2f} jobs/s | Latency: {latency:.2f}s | {j['job_id']}")

print(f"Inference complete! Results saved to {OUT_FILE}")"""),

    ("code", """# Post-run summary
answers_count = 0
with open(OUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            answers_count += 1
print(f"Total collected answers in {OUT_FILE.name}: {answers_count}")"""),
]


def build_notebook():
    nb = {
        "cells": [
            {
                "cell_type": ctype,
                "metadata": {},
                "source": src.splitlines(keepends=True),
                **({"execution_count": None, "outputs": []} if ctype == "code" else {}),
            }
            for ctype, src in CELLS
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated notebook: {OUT}")


if __name__ == "__main__":
    build_notebook()

