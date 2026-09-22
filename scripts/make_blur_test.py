from pathlib import Path
from PIL import Image, ImageFilter

# Input folder: final 20 clean images
input_dir = Path("data/pilot/final_images")

# Output base folder
output_base = Path("data/pilot/corruptions/blur")

# Blur levels
levels = {
    "mild": 1,
    "medium": 3,
    "severe": 5
}

# Get all jpg images
image_paths = sorted(input_dir.glob("*.jpg"))

print(f"Found {len(image_paths)} images in {input_dir}")

for image_path in image_paths:
    image_id = image_path.stem

    for level, radius in levels.items():
        # Decode the original clean JPEG fresh for every severity so each
        # blur is applied directly to the clean source, never to a
        # previously blurred or re-encoded image.
        clean_img = Image.open(image_path).convert("RGB")

        out_dir = output_base / level
        out_dir.mkdir(parents=True, exist_ok=True)

        blurred = clean_img.filter(ImageFilter.GaussianBlur(radius=radius))

        out_path = out_dir / f"{image_id}.png"
        blurred.save(out_path, format="PNG")

    print(f"Processed: {image_path.name}")

print("Done. Blur versions created for all images.")