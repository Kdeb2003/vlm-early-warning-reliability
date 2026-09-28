"""Read-only diagnostic: per-step raw-logit argmax vs processed-score argmax
for the single previously-failing condition (image_id=2385984, severity=medium).

Not part of the frozen pipeline. Duplicates only the minimal generate() call
already used by process_sample, purely to print the comparison table the
forensic report asked for. Does not modify or replace any project file.
"""
import csv
import sys
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

REPO_ROOT = Path.home() / "vlm-ewr-repo"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_clean_inference import DEFAULT_CONFIG_PATH, load_config, resolve_dtype  # noqa: E402

manifest_path = REPO_ROOT / "data" / "pilot" / "blur_manifest.csv"

with open(manifest_path, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

row = next(r for r in rows if r["image_id"] == "2385984" and r["severity"] == "medium")
print("Manifest row:", row)

config = load_config(DEFAULT_CONFIG_PATH)
model_id = config["model_id"]
revision = config["revision"]
dtype = resolve_dtype(config["dtype"])
do_sample = config["do_sample"]
num_beams = config["num_beams"]
max_new_tokens = config["max_new_tokens"]
prompt_template = config["prompt_template"]

processor = AutoProcessor.from_pretrained(model_id, revision=revision)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, revision=revision, dtype=dtype, device_map="auto",
)
model.eval()

image = Image.open(REPO_ROOT / row["image_path"]).convert("RGB")
prompt = prompt_template.format(question=row["question"])
messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(text=[chat_text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        do_sample=do_sample,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        output_scores=True,
        output_logits=True,
    )

new_tokens = outputs.sequences[0][inputs.input_ids.shape[1]:]
num_steps = len(new_tokens)

print(f"\nrepetition_penalty in effect: {model.generation_config.repetition_penalty}")
print(f"num_steps = {num_steps}")
print(f"{'step':>4} {'gen_id':>8} {'raw_argmax':>11} {'proc_argmax':>12} {'gen==proc':>10}")
for i in range(num_steps):
    token_id = int(new_tokens[i].item())
    raw_argmax = int(torch.argmax(outputs.logits[i][0].to(torch.float32)).item())
    proc_argmax = int(torch.argmax(outputs.scores[i][0].to(torch.float32)).item())
    print(f"{i:>4} {token_id:>8} {raw_argmax:>11} {proc_argmax:>12} {str(token_id == proc_argmax):>10}")

decoded = processor.batch_decode([new_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=True)[0].strip()
print(f"\ngenerated_answer (skip_special_tokens=True): {decoded!r}")
print(f"generated_token_ids: {[int(t) for t in new_tokens.tolist()]}")
