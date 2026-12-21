from __future__ import annotations
from typing import List  # noqa: F401
import streamlit as st

from recognition_deepface import RecognizerDeepFace


# Color palette now lives in analysis_core so the API can use it too.
from analysis_core import COLOR_PALETTE  # noqa: F401


# ---------- FAKE NAMES BY GENDER (YOUR LISTS) ----------
FEMALE_NAMES = [
    "Sarah",
    "Emily",
    "Emma",
    "Sophia",
    "Olivia",
    "Patricia",
    "Stephanie",
    "Michelle",
    "Val",
    "Mirna",
    "Kaily",
    "Mandel",
    "Ammy",
]

MALE_NAMES = [
    "Mike",
    "Saher",
    "Jake",
    "Liam",
    "Noah",
    "Abdallah",
    "Hasan",
    "Mohamad",
    "Kathem",
    "Muneer",
    "Cal",
    "Andrew",
]


# ---------- CACHED RECOGNIZER (LAZY-LOADED) ----------
@st.cache_resource
def get_recognizer() -> RecognizerDeepFace:
    """
    Lazily create and cache the RecognizerDeepFace instance.

    This avoids loading Facenet512 + DB at import time, which is heavy
    in constrained environments like Streamlit Cloud.
    """
    return RecognizerDeepFace(model_name="Facenet512")
