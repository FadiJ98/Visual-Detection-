from __future__ import annotations
from typing import List, Dict, Any

import cv2
import numpy as np
import streamlit as st
import random

from layout import set_black_background
from navigation import top_nav
from state import go_results
from analysis_core import analyze_faces
from detection_config import FEMALE_NAMES, MALE_NAMES, get_recognizer


def page_loading() -> None:
    set_black_background()
    top_nav()  # just Home

    # Centered GIF (big)
    st.markdown(
        """
        <div style="display:flex; justify-content:center; align-items:center; height:80vh;">
          <div style="text-align:center;">
            <img src="https://miro.medium.com/v2/1*4Tr0FOsdUgkF32T3mdu6pg.gif"
                 style="width:760px; max-width:90vw; border-radius:20px;"/>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Only run detection once when pending_detection is True
    if st.session_state.pending_detection and st.session_state.uploaded_image_bytes:
        with st.spinner("Running DeepFace analysis..."):
            img_bytes = st.session_state.uploaded_image_bytes
            file_bytes = np.frombuffer(img_bytes, np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if bgr is None:
                st.session_state.pending_detection = False
                st.error("Failed to read image. Try another file.")
                return

            try:
                faces, annotated = analyze_faces(
                    bgr, st.session_state.detector_backend, get_recognizer()
                )
            except Exception as e:
                st.session_state.pending_detection = False
                st.error(f"DeepFace error: {e}")
                return

            results_table: List[Dict[str, Any]] = []
            for f in faces:
                name = f["name"]

                # ---------- FAKE NAME GENERATION WHEN UNKNOWN ----------
                if name == "Unknown":
                    g = f["gender"].lower()
                    if "woman" in g or "female" in g:
                        name = random.choice(FEMALE_NAMES)
                    elif "man" in g or "male" in g:
                        name = random.choice(MALE_NAMES)
                    else:
                        name = random.choice(FEMALE_NAMES + MALE_NAMES)

                results_table.append(
                    {
                        "Face #": f["index"],
                        "Color": f["color_name"],
                        "Name": name,
                        "Gender": f["gender"],
                        "Emotion": f["emotion"],
                    }
                )

            st.session_state.annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.session_state.results_table = results_table

            st.session_state.pending_detection = False
            go_results()

            if hasattr(st, "rerun"):
                st.rerun()
            elif hasattr(st, "experimental_rerun"):
                st.experimental_rerun()
