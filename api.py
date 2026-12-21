"""
Visual Detection API.

Run locally:
    uvicorn api:app --host 0.0.0.0 --port 7860

Endpoints:
    GET  /health   -> check the server is up
    POST /analyze  -> faces with name, gender, emotion + annotated image
    POST /ela      -> error level analysis heatmap (edited-area hints)

The Lovable website sends images here and shows the results.
"""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from analysis_core import (
    VALID_BACKENDS,
    analyze_faces,
    decode_image,
    encode_png_base64,
    error_level_analysis,
)
from recognition_deepface import RecognizerDeepFace

MAX_UPLOAD_MB = 10

app = FastAPI(title="Visual Detection API", version="1.0")

# Which websites may call this API. Set ALLOWED_ORIGINS to your Lovable
# site's URL (comma separated for more than one). "*" allows any site.
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_recognizer() -> RecognizerDeepFace:
    """Load Facenet512 and the faces_db folder once, on first use."""
    return RecognizerDeepFace(model_name="Facenet512")


async def read_upload(file: UploadFile):
    """Read an uploaded image and turn it into a BGR array."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image is over {MAX_UPLOAD_MB} MB.")
    bgr = decode_image(data)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not read that image. Try a JPG or PNG.")
    return bgr


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    detector_backend: str = Form("opencv"),
):
    if detector_backend not in VALID_BACKENDS:
        raise HTTPException(status_code=400, detail=f"detector_backend must be one of {sorted(VALID_BACKENDS)}.")

    bgr = await read_upload(file)

    try:
        faces, annotated = analyze_faces(bgr, detector_backend, get_recognizer())
    except ValueError:
        # DeepFace raises ValueError when it can't find a face
        return {"faces": [], "annotated_image": encode_png_base64(bgr),
                "width": bgr.shape[1], "height": bgr.shape[0],
                "message": "No faces found."}

    return {
        "faces": faces,
        "annotated_image": encode_png_base64(annotated),
        "width": bgr.shape[1],
        "height": bgr.shape[0],
        "message": f"Found {len(faces)} face(s).",
    }


@app.post("/ela")
async def ela(file: UploadFile = File(...)):
    bgr = await read_upload(file)
    heatmap, score = error_level_analysis(bgr)
    return {
        "heatmap_image": encode_png_base64(heatmap),
        "score": score,
        "note": "Bright areas compressed differently from the rest and may have been edited. "
                "This is a hint to check, not proof.",
    }
