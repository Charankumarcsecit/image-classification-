from transformers import pipeline
from PIL import Image, ImageDraw, ImageFont
import sys
import json
import os

def main():
    if len(sys.argv) < 2:
        print("Usage: python classify_one.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    # Use the fine-tuned DETR model for object detection
    detector = pipeline("object-detection", model="facebook/detr-resnet-50")

    img = Image.open(image_path).convert("RGB")
    results = detector(img)

    # Annotate the image with bounding boxes and labels
    draw = ImageDraw.Draw(img)
    try:
        # Try to use a default font; fallback to default if not available
        font = ImageFont.truetype("arial.ttf", 40)  # Increased font size to 40
    except IOError:
        font = ImageFont.load_default()

    for result in results:
        box = result['box']
        label = result['label']
        score = result['score']

        # Draw bounding box
        draw.rectangle([box['xmin'], box['ymin'], box['xmax'], box['ymax']], outline="red", width=3)

        # Draw label with score
        text = f"{label}: {score:.2f}"
        draw.text((box['xmin'], box['ymin'] - 40), text, fill="red", font=font)

    # Save the annotated image
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    annotated_path = f"classified_{base_name}.jpg"
    img.save(annotated_path)
    print(f"Annotated image saved as {annotated_path}")

    # Save detection results to JSON
    with open('detection_output.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
