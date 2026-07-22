"""
Pure utility functions for annotated-glass.

These helpers have no GUI or camera dependencies and can be unit-tested in
headless environments.
"""

import json
import re

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Colours used for successive bounding boxes (hex strings for PIL)
# ---------------------------------------------------------------------------
_BOX_COLORS = [
    "#FF3333", "#33FF33", "#3399FF", "#FFD700",
    "#FF33FF", "#33FFFF", "#FF8C00", "#9B59B6",
    "#1ABC9C", "#E74C3C", "#F39C12", "#2ECC71",
]


def extract_json(text: str) -> dict:
    """Return a dict parsed from *text*, which may contain surrounding prose.

    Attempts, in order:

    1. Direct ``json.loads`` on the stripped text.
    2. Extraction from a Markdown fenced code block (```...```).
    3. Extraction of the outermost ``{...}`` substring.
    4. Falls back to ``{"objects": []}`` if nothing works.
    """
    text = text.strip()

    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Markdown code block
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # 3. Outermost JSON object
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {"objects": []}


def draw_annotations(image: Image.Image, objects: list) -> Image.Image:
    """Draw bounding boxes and labels on *image* for each entry in *objects*.

    *objects* is a list of dicts with keys ``"label"`` and ``"bbox"``
    (``[x1, y1, x2, y2]`` normalised to ``[0, 1]``).  Returns the annotated
    ``PIL.Image``.
    """
    if not objects:
        return image

    draw = ImageDraw.Draw(image)
    img_w, img_h = image.size

    # Try to load a readable TrueType font; fall back to PIL's built-in default.
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont
    for font_name in (
        "arial.ttf", "Arial.ttf",
        "DejaVuSans.ttf", "LiberationSans-Regular.ttf",
    ):
        try:
            font = ImageFont.truetype(font_name, 18)
            break
        except (IOError, OSError):
            continue
    else:
        font = ImageFont.load_default()

    for idx, obj in enumerate(objects):
        bbox = obj.get("bbox", [])
        label = str(obj.get("label", "")).strip()

        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = (float(v) for v in bbox)

        # If the model returned pixel coordinates instead of normalised ones,
        # convert them into [0, 1].
        if max(x1, y1, x2, y2) > 1.0:
            x1 /= img_w
            x2 /= img_w
            y1 /= img_h
            y2 /= img_h

        px1 = int(max(0.0, x1) * img_w)
        py1 = int(max(0.0, y1) * img_h)
        px2 = int(min(1.0, x2) * img_w)
        py2 = int(min(1.0, y2) * img_h)

        color = _BOX_COLORS[idx % len(_BOX_COLORS)]

        # Thick bounding box (drawn as nested rectangles for portability)
        for offset in range(3):
            draw.rectangle(
                [px1 - offset, py1 - offset, px2 + offset, py2 + offset],
                outline=color,
            )

        if label:
            # Measure text to size the background label chip
            try:
                bb = font.getbbox(label)
                text_w = bb[2] - bb[0]
                text_h = bb[3] - bb[1]
            except AttributeError:
                text_w = len(label) * 9
                text_h = 16

            pad = 4
            chip_x1 = px1
            chip_y1 = max(0, py1 - text_h - pad * 2)
            chip_x2 = px1 + text_w + pad * 2
            chip_y2 = py1

            draw.rectangle([chip_x1, chip_y1, chip_x2, chip_y2], fill=color)
            draw.text(
                (chip_x1 + pad, chip_y1 + pad),
                label,
                fill="white",
                font=font,
            )

    return image
