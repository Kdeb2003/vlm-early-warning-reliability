from pathlib import Path

import numpy as np
from PIL import Image

# Input folder: final 20 clean images
input_dir = Path("data/pilot/final_images")

# Output base folder
output_base = Path("data/pilot/corruptions/noise")

# Gaussian noise levels (standard deviation, applied in pixel-value units)
levels = {
    "mild": 10,
    "medium": 25,
    "severe": 50,
}

MASTER_SEED = 20260924

# Get all jpg images
image_paths = sorted(input_dir.glob("*.jpg"))

print(f"Found {len(image_paths)} images in {input_dir}")

for image_path in image_paths:
    image_id = image_path.stem

    # Decode the original clean JPEG once per image.
    clean_img = Image.open(image_path).convert("RGB")
    clean_array = np.asarray(clean_img, dtype=np.float32)

    # Deterministic per-image RNG, independent of iteration order and of
    # any other image's seed.
    seed_sequence = np.random.SeedSequence([MASTER_SEED, int(image_id)])
    rng = np.random.default_rng(seed_sequence)

    # Generate ONE base standard-normal noise field for this image, reused
    # unscaled across every severity so mild/medium/severe differ only in
    # noise magnitude (sigma), never in spatial realization.
    base_noise = rng.normal(loc=0.0, scale=1.0, size=clean_array.shape)

    for level, sigma in levels.items():
        noisy = clean_array + sigma * base_noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)

        out_dir = output_base / level
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / f"{image_id}.png"
        Image.fromarray(noisy).save(out_path, format="PNG")

    print(f"Processed: {image_path.name}")

print("Done. Gaussian-noise versions created for all images.")
