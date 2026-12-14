
from pathlib import Path
from collections import Counter
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
import ultralytics
import csv
import platform

# =====================================================
# 1. EXPERIMENT CONFIGURATION
# =====================================================

torch.set_num_threads(6)

BASE = Path("/mnt/e/CP10_Final_Comparison")

EXP = BASE / "experiment_20261212_080256"

MANIFEST = EXP / "image_manifest.csv"

OUT = BASE / "F5_reproduction_recreated"

FIGURES = OUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

ELEPHANT_MODEL_PATH = (
    Path.home()
    / "Elephant_Research/v2_training/"
    "elephant_yolov8n_hardneg_clean/"
    "weights/best.pt"
)

ANIMAL31_MODEL_PATH = (
    Path.home()
    / "CP10_Animal31/models/best.pt"
)

IMAGE_SIZE = 640
CONFIDENCE = 0.25
NMS_IOU = 0.70
DEVICE = "cpu"

# =====================================================
# 2. VERIFY INPUTS AND CHECKPOINTS
# =====================================================

assert MANIFEST.is_file(), f"Missing manifest: {MANIFEST}"

assert ELEPHANT_MODEL_PATH.is_file(), (
    f"Missing Elephant V2 model: {ELEPHANT_MODEL_PATH}"
)

assert ANIMAL31_MODEL_PATH.is_file(), (
    f"Missing Animal31 model: {ANIMAL31_MODEL_PATH}"
)

with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
    manifest = list(csv.DictReader(f))

assert len(manifest) == 16, (
    f"Expected 16 images, found {len(manifest)}"
)

for item in manifest:
    source = Path(item["Source"])

    assert source.is_file(), (
        f"Missing input image: {source}"
    )

category_counts = Counter(
    item["Category"] for item in manifest
)

print("===== INPUT VERIFICATION =====")
print("Total images:", len(manifest))
print("Categories:", dict(category_counts))

# =====================================================
# 3. LOAD BOTH MODELS
# =====================================================

print("\n===== LOADING MODELS =====")

models = {
    "Elephant-only V2": YOLO(
        str(ELEPHANT_MODEL_PATH)
    ),

    "Animal31": YOLO(
        str(ANIMAL31_MODEL_PATH)
    )
}

assert len(models["Elephant-only V2"].names) == 1
assert len(models["Animal31"].names) == 31

print("Elephant-only V2:", models["Elephant-only V2"].names)
print("Animal31 classes:", len(models["Animal31"].names))

# =====================================================
# 4. IMAGE PANEL CONFIGURATION
# =====================================================

PANEL_WIDTH = 640
PANEL_HEIGHT = 480
TOP_MARGIN = 75
LEFT_MARGIN = 25
GAP = 20
BOTTOM_MARGIN = 65

CANVAS_WIDTH = (
    LEFT_MARGIN * 2
    + PANEL_WIDTH * 3
    + GAP * 2
)

CANVAS_HEIGHT = (
    TOP_MARGIN
    + PANEL_HEIGHT
    + BOTTOM_MARGIN
)

def load_font(size, bold=False):

    if bold:
        font_path = (
            "/usr/share/fonts/truetype/"
            "dejavu/DejaVuSans-Bold.ttf"
        )
    else:
        font_path = (
            "/usr/share/fonts/truetype/"
            "dejavu/DejaVuSans.ttf"
        )

    try:
        return ImageFont.truetype(font_path, size)

    except OSError:
        return ImageFont.load_default()


TITLE_FONT = load_font(23, bold=True)
HEADER_FONT = load_font(18, bold=True)
FOOTER_FONT = load_font(14)


def fit_panel(image):

    image = ImageOps.contain(
        image.convert("RGB"),
        (PANEL_WIDTH, PANEL_HEIGHT),
        method=Image.Resampling.LANCZOS
    )

    panel = Image.new(
        "RGB",
        (PANEL_WIDTH, PANEL_HEIGHT),
        "white"
    )

    x = (PANEL_WIDTH - image.width) // 2
    y = (PANEL_HEIGHT - image.height) // 2

    panel.paste(image, (x, y))

    return panel


def create_comparison_figure(
    original,
    elephant_prediction,
    animal31_prediction,
    image_id,
    category,
    output_name
):

    canvas = Image.new(
        "RGB",
        (CANVAS_WIDTH, CANVAS_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    headings = [
        "Original Image",
        "Elephant-only V2",
        "Animal31"
    ]

    images = [
        original,
        elephant_prediction,
        animal31_prediction
    ]

    for index, (heading, image) in enumerate(
        zip(headings, images)
    ):

        x = LEFT_MARGIN + index * (
            PANEL_WIDTH + GAP
        )

        draw.text(
            (x + 5, 25),
            heading,
            fill="black",
            font=HEADER_FONT
        )

        panel = fit_panel(image)

        canvas.paste(
            panel,
            (x, TOP_MARGIN)
        )

        draw.rectangle(
            [
                x,
                TOP_MARGIN,
                x + PANEL_WIDTH - 1,
                TOP_MARGIN + PANEL_HEIGHT - 1
            ],
            outline="black",
            width=2
        )

    footer = (
        f"Image ID: {image_id} | "
        f"Category: {category} | "
        f"Size: {IMAGE_SIZE} | "
        f"Confidence: {CONFIDENCE} | "
        f"NMS IoU: {NMS_IOU}"
    )

    draw.text(
        (LEFT_MARGIN, TOP_MARGIN + PANEL_HEIGHT + 20),
        footer,
        fill="black",
        font=FOOTER_FONT
    )

    canvas.save(
        FIGURES / output_name,
        format="PNG",
        optimize=True
    )

# =====================================================
# 5. RUN IDENTICAL IMAGE PREDICTIONS
# =====================================================

detection_records = []
manifest_records = []

print("\n===== STARTING QUALITATIVE COMPARISON =====")

for item in manifest:

    image_id = item["Image_ID"]
    category = item["Category"]

    source_path = Path(item["Source"])
    output_name = item["Output"]

    print(
        f"\nImage {image_id}/16:",
        source_path.name
    )

    original = Image.open(
        source_path
    ).convert("RGB")

    predictions = {}
    annotated_images = {}

    for model_name, model in models.items():

        results = model.predict(
            source=str(source_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=NMS_IOU,
            device=DEVICE,
            max_det=300,
            verbose=False
        )

        result = results[0]

        predictions[model_name] = result

        # Ultralytics returns annotated image in BGR.
        annotated = result.plot(
            labels=True,
            conf=True,
            line_width=2
        )

        annotated_images[model_name] = Image.fromarray(
            annotated[:, :, ::-1]
        )

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:

            detection_records.append([
                image_id,
                category,
                source_path.name,
                model_name,
                "No detection",
                "",
                "",
                "",
                "",
                ""
            ])

            print(model_name, ": No detection")

            continue

        detected_classes = []

        for box in boxes:

            class_id = int(box.cls[0].item())

            class_name = model.names[class_id]

            confidence = float(
                box.conf[0].item()
            )

            coordinates = [
                float(value)
                for value in box.xyxy[0].tolist()
            ]

            xmin, ymin, xmax, ymax = coordinates

            detection_records.append([
                image_id,
                category,
                source_path.name,
                model_name,
                class_name,
                f"{confidence:.5f}",
                xmin,
                ymin,
                xmax,
                ymax
            ])

            detected_classes.append(
                f"{class_name} ({confidence:.2f})"
            )

        print(
            model_name,
            ":",
            ", ".join(detected_classes)
        )

    # =================================================
    # 6. CREATE THREE-PANEL COMPARISON
    # =================================================

    create_comparison_figure(
        original=original,
        elephant_prediction=annotated_images[
            "Elephant-only V2"
        ],
        animal31_prediction=annotated_images[
            "Animal31"
        ],
        image_id=image_id,
        category=category,
        output_name=output_name
    )

    manifest_records.append([
        image_id,
        category,
        str(source_path),
        output_name
    ])

# =====================================================
# 7. EXPORT DETECTION RESULTS
# =====================================================

detection_csv = OUT / "detection_results.csv"

with open(
    detection_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image_ID",
        "Category",
        "Filename",
        "Model",
        "Class",
        "Confidence",
        "Xmin",
        "Ymin",
        "Xmax",
        "Ymax"
    ])

    writer.writerows(detection_records)


manifest_csv = OUT / "image_manifest.csv"

with open(
    manifest_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image_ID",
        "Category",
        "Source",
        "Output"
    ])

    writer.writerows(manifest_records)

# =====================================================
# 8. SAVE EXPERIMENT CONFIGURATION
# =====================================================

config_file = OUT / "experiment_configuration.txt"

with open(config_file, "w") as f:

    f.write("QUALITATIVE COMPARATIVE DETECTION\n")
    f.write("=" * 50 + "\n")

    f.write(f"Python: {platform.python_version()}\n")
    f.write(f"PyTorch: {torch.__version__}\n")
    f.write(f"Ultralytics: {ultralytics.__version__}\n")

    f.write(f"Image size: {IMAGE_SIZE}\n")
    f.write(f"Confidence threshold: {CONFIDENCE}\n")
    f.write(f"NMS IoU: {NMS_IOU}\n")
    f.write(f"Device: {DEVICE}\n")

    f.write(f"Total images: {len(manifest)}\n")

    f.write(
        f"Elephant-only V2 model: "
        f"{ELEPHANT_MODEL_PATH}\n"
    )

    f.write(
        f"Animal31 model: "
        f"{ANIMAL31_MODEL_PATH}\n"
    )

# =====================================================
# 9. FINAL VERIFICATION
# =====================================================

generated_figures = list(
    FIGURES.glob("*.png")
)

assert len(generated_figures) == 16, (
    "Comparison figure count mismatch"
)

print("\n" + "=" * 60)
print("QUALITATIVE COMPARISON COMPLETED")
print("=" * 60)

print("Total images:", len(manifest))
print("Generated figures:", len(generated_figures))
print("Detection records:", len(detection_records))

print("Figures:", FIGURES)
print("Detection CSV:", detection_csv)
print("Manifest CSV:", manifest_csv)
print("Configuration:", config_file)

print("\nF.5 REPRODUCTION SUCCESSFUL")
