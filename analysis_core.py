"""
Shared face analysis logic.

Used by both the Streamlit app (page_loading.py) and the API (api.py),
so neither one has to copy the other's code. Nothing in here imports
Streamlit.
"""
from __future__ import annotations

import base64
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from deepface import DeepFace

from recognition_deepface import RecognizerDeepFace

# ---------- COLOR PALETTE (name, BGR) ----------
COLOR_PALETTE: List[Tuple[str, Tuple[int, int, int]]] = [
    ("Blue",       (255,  80,  20)),
    ("Green",      ( 80, 220,  80)),
    ("Orange",     ( 40, 140, 255)),
    ("Yellow",     ( 40, 230, 255)),
    ("Purple",     (200,  80, 200)),
    ("Brown",      ( 40,  60, 140)),
    ("Gray",       (160, 160, 160)),
    ("Red",        ( 40,  40, 255)),
    ("Olive",      ( 60, 120,  60)),
    ("Maroon",     ( 40,  40, 140)),
    ("Violet",     (230, 130, 230)),
    ("Charcoal",   ( 60,  60,  60)),
    ("Magenta",    (230,  80, 230)),
    ("Bronze",     ( 60, 120, 200)),
    ("Cream",      (210, 220, 230)),
    ("Tan",        (140, 180, 220)),
    ("Teal",       (140, 200, 140)),
    ("Black",      (  0,   0,   0)),
    ("Mustard",    ( 60, 200, 220)),
    ("Navy Blue",  (180,  60,  40)),
    ("Coral",      (120, 160, 255)),
    ("Burgundy",   ( 40,  40, 110)),
    ("Lavender",   (220, 200, 250)),
    ("Mauve",      (200, 180, 220)),
    ("Peach",      (180, 200, 240)),
    ("Rust",       ( 60,  80, 160)),
    ("Gold",       ( 40, 200, 255)),
    ("Pink",       (220, 180, 250)),
    ("Silver",     (200, 200, 200)),
    ("Cyan",       (250, 220,  80)),
]

VALID_BACKENDS = {"opencv", "retinaface"}


def bgr_to_hex(color_bgr: Tuple[int, int, int]) -> str:
    """Turn an OpenCV BGR color into a web hex color like #1450ff."""
    b, g, r = color_bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def decode_image(img_bytes: bytes) -> np.ndarray | None:
    """Turn uploaded file bytes into a BGR image (or None if unreadable)."""
    arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_png_base64(bgr: np.ndarray) -> str:
    """Turn a BGR image into a base64 PNG string the browser can show."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Could not encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ---------- FACE ANALYSIS ----------
def analyze_faces(
    bgr: np.ndarray,
    detector_backend: str,
    recognizer: RecognizerDeepFace,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Find faces, then get gender, emotion and identity for each one.

    Returns (faces, annotated_bgr). Each face is a dict with its box,
    color, name, distance, gender and emotion. Faces are sorted
    top-to-bottom, then left-to-right.

    Raises ValueError if DeepFace finds no face.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    result = DeepFace.analyze(
        img_path=rgb,
        actions=["emotion", "gender"],
        enforce_detection=True,
        detector_backend=detector_backend,
    )

    faces_raw = result if isinstance(result, list) else [result]
    annotated = bgr.copy()
    h, w = bgr.shape[:2]

    # --- Build sortable list of face boxes ---
    boxes: List[Dict[str, Any]] = []
    for r in faces_raw:
        region = r.get("region") or {}
        x = int(region.get("x", 0))
        y = int(region.get("y", 0))
        fw = int(region.get("w", 0))
        fh = int(region.get("h", 0))

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w - 1, x + fw), min(h - 1, y + fh)
        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append({"r": r, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0})

    boxes.sort(key=lambda b: (b["cy"], b["cx"]))

    # --- Label each face and draw its box ---
    faces: List[Dict[str, Any]] = []
    for idx, b in enumerate(boxes, start=1):
        r = b["r"]
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]

        emotion = r.get("dominant_emotion", "unknown")
        gender = r.get("dominant_gender")
        if not gender:
            raw_gender = r.get("gender")
            if isinstance(raw_gender, dict) and raw_gender:
                gender = max(raw_gender, key=raw_gender.get)
            else:
                gender = raw_gender or "Unknown"

        name, dist = recognizer.infer(bgr[y1:y2, x1:x2])

        color_name, color_bgr = COLOR_PALETTE[(idx - 1) % len(COLOR_PALETTE)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, 3)

        faces.append({
            "index": idx,
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "color_name": color_name,
            "color_hex": bgr_to_hex(color_bgr),
            "name": name,
            "distance": round(float(dist), 3),
            "gender": str(gender),
            "emotion": str(emotion),
        })

    return faces, annotated


# ---------- ERROR LEVEL ANALYSIS (ELA) ----------
def error_level_analysis(
    bgr: np.ndarray, quality: int = 90, scale: int = 15
) -> Tuple[np.ndarray, float]:
    """
    Re-save the image as a JPEG and compare it to the original.

    Areas that were pasted in or edited often re-compress differently,
    so they light up brighter in the heatmap. This is a hint for a
    person to look at, not proof of editing.

    Returns (heatmap_bgr, score). The score is the mean difference
    (0-255) before brightening; higher means less uniform compression.
    """
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not re-compress image")
    resaved = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    diff = cv2.absdiff(bgr, resaved)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    score = float(gray.mean())

    boosted = cv2.convertScaleAbs(gray, alpha=scale)
    heatmap = cv2.applyColorMap(boosted, cv2.COLORMAP_JET)
    return heatmap, round(score, 3)
