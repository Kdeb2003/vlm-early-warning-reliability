from pathlib import Path
from PIL import Image, ImageEnhance

# Input folder: final 20 clean images
input_dir = Path("data/pilot/final_images")

# Output base folder
output_base = Path("data/pilot/corruptions/dark")

# Brightness levels (factor passed to ImageEnhance.Brightness)
levels = {
    "mild": 0.75,
    "medium": 0.50,
    "severe": 0.25,
}

# Get all jpg images
image_paths = sorted(input_dir.glob("*.jpg"))

print(f"Found {len(image_paths)} images in {input_dir}")

for image_path in image_paths:
    image_id = image_path.stem

    for level, factor in levels.items():
        # Decode the original clean JPEG fresh for every severity so each
        # darkness level is applied directly to the clean source, never to a
        # previously darkened or re-encoded image.
        clean_img = Image.open(image_path).convert("RGB")

        out_dir = output_base / level
        out_dir.mkdir(parents=True, exist_ok=True)

        darkened = ImageEnhance.Brightness(clean_img).enhance(factor)

        out_path = out_dir / f"{image_id}.png"
        darkened.save(out_path, format="PNG")

    print(f"Processed: {image_path.name}")

print("Done. Darkness versions created for all images.")
