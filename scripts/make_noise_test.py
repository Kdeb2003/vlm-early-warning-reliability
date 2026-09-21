from pathlib import Path
from PIL import Image
import numpy as np

input_dir = Path("data/pilot/final_images")
output_base = Path("data/pilot/corruptions/noise")

levels = {
    "mild": 10,
    "medium": 25,
    "severe": 50
}

image_paths = sorted(input_dir.glob("*.jpg"))
print(f"Found {len(image_paths)} images in {input_dir}")

for image_path in image_paths:
    img = Image.open(image_path).convert("RGB")
    img_array = np.array(img).astype(np.float32)

    for level, std in levels.items():
        out_dir = output_base / level
        out_dir.mkdir(parents=True, exist_ok=True)

        noise = np.random.normal(0, std, img_array.shape)
        noisy = img_array + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)

        out_path = out_dir / image_path.name
        Image.fromarray(noisy).save(out_path)

    print(f"Processed: {image_path.name}")

print("Done. Noise versions created for all images.")