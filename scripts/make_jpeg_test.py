from pathlib import Path
from PIL import Image

input_dir = Path("data/pilot/final_images")
output_base = Path("data/pilot/corruptions/jpeg")

levels = {
    "mild": 70,
    "medium": 40,
    "severe": 15
}

image_paths = sorted(input_dir.glob("*.jpg"))

print(f"Found {len(image_paths)} images")

for image_path in image_paths:

    img = Image.open(image_path).convert("RGB")

    for level, quality in levels.items():

        out_dir = output_base / level
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / image_path.name

        img.save(
            out_path,
            format="JPEG",
            quality=quality,
            subsampling=2
        )

    print(f"Processed: {image_path.name}")

print("Done. JPEG-corrupted versions created.")