import json
import math
import re
import string

with open("results/jpeg_smoke_2353402_mild/mild/2353402_0121906.json") as f:
    r = json.load(f)

checks = []
checks.append(("image_id", r["image_id"] == "2353402"))
checks.append(("question_id", r["question_id"] == "0121906"))
checks.append(("question", r["question"] == "Which kind of vehicle is it?"))
checks.append(("ground_truth", r["ground_truth"] == "train"))
checks.append(("severity", r["severity"] == "mild"))
checks.append(("jpeg_quality", r["jpeg_quality"] == 70))
checks.append(("jpeg_subsampling", r["jpeg_subsampling"] == 2))
checks.append(("jpeg_optimize", r["jpeg_optimize"] == False))
checks.append(("jpeg_progressive", r["jpeg_progressive"] == False))
checks.append(("corruption", r["corruption"] == "jpeg_recompression"))
checks.append(("model_revision", r["model_revision"] == "c747f21f03e7d0792c30766310bd7d8de17eeeb3"))
checks.append(("do_sample", r["do_sample"] == False))
checks.append(("num_beams", r["num_beams"] == 1))
checks.append(("max_new_tokens", r["max_new_tokens"] == 16))
checks.append(("entropy_log_base", r["entropy_log_base"] == "natural"))
checks.append(("entropy_unit", r["entropy_unit"] == "nats"))

for name, ok in checks:
    print(f"{name}: {'PASS' if ok else 'FAIL'}")

print()
print("generated_answer:", r["generated_answer"])
print("image_path:", r["image_path"])
print()

metrics = ["mean_generated_token_probability", "min_generated_token_probability",
           "mean_predictive_entropy", "max_predictive_entropy", "mean_token_nll"]
nan_count = 0
inf_count = 0
bad_prob = 0
bad_entropy = 0
bad_nll = 0

for m in metrics:
    v = r[m]
    finite = math.isfinite(v)
    print(f"{m} = {v}  finite={finite}")
    if isinstance(v, float) and math.isnan(v):
        nan_count += 1
    if isinstance(v, float) and math.isinf(v):
        inf_count += 1

p_mean = r["mean_generated_token_probability"]
p_min = r["min_generated_token_probability"]
if not (0 <= p_mean <= 1):
    bad_prob += 1
if not (0 <= p_min <= 1):
    bad_prob += 1
if not (math.isfinite(r["mean_predictive_entropy"]) and r["mean_predictive_entropy"] >= 0):
    bad_entropy += 1
if not (math.isfinite(r["max_predictive_entropy"]) and r["max_predictive_entropy"] >= 0):
    bad_entropy += 1
if not (math.isfinite(r["mean_token_nll"]) and r["mean_token_nll"] >= 0):
    bad_nll += 1

print()
print("NaN count:", nan_count)
print("Inf count:", inf_count)
print("invalid probability count:", bad_prob)
print("invalid entropy count:", bad_entropy)
print("invalid NLL count:", bad_nll)
print("num_non_special_answer_tokens:", r["num_non_special_answer_tokens"], ">=1:", r["num_non_special_answer_tokens"] >= 1)
print("num_generated_steps:", r["num_generated_steps"])
print("generated_token_ids:", r["generated_token_ids"])
print("excluded_special_token_steps:", r["excluded_special_token_steps"])

# frozen normalization for correctness reporting only
def normalize(s):
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s

norm_answer = normalize(r["generated_answer"])
norm_gt = normalize(r["ground_truth"])
print()
print("normalized generated_answer:", norm_answer)
print("normalized ground_truth:", norm_gt)
print("exact match after normalization:", norm_answer == norm_gt)
