from pathlib import Path
from PIL import Image, ImageEnhance

# Input folder: your final 20 clean images
input_dir = Path("data/pilot/final_images")

# Output base folder
output_base = Path("data/pilot/corruptions/dark")

# Brightness levels
levels = {
    "mild": 0.75,
    "medium": 0.50,
    "severe": 0.25
}

# Get all jpg images
image_paths = sorted(input_dir.glob("*.jpg"))

print(f"Found {len(image_paths)} images in {input_dir}")

for image_path in image_paths:
    img = Image.open(image_path).convert("RGB")

    for level, factor in levels.items():
        out_dir = output_base / level
        out_dir.mkdir(parents=True, exist_ok=True)

        enhancer = ImageEnhance.Brightness(img)
        degraded = enhancer.enhance(factor)

        out_path = out_dir / image_path.name
        degraded.save(out_path)

    print(f"Processed: {image_path.name}")

print("Done. Dark versions created for all images.")