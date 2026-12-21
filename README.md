---
title: Visual Detection API
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
---

# Visual-Detection-

Face detection and analysis with DeepFace. It finds faces, then labels each one with gender, emotion and identity (when the person is in `faces_db/`).

There are two ways to run it:

- **Streamlit app** (`streamlit_app.py`), the original UI.
- **API** (`api.py`), which a separate website (built in Lovable) calls to do the same analysis.

Both use the same code in `analysis_core.py`.

## API

### Run locally

```bash
pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 7860
```

Interactive docs are at http://localhost:7860/docs.

### Endpoints

| Method | Path | Send | Get back |
| :- | :- | :- | :- |
| GET | `/health` | nothing | `{"status": "ok"}` |
| POST | `/analyze` | form-data: `file` (image), `detector_backend` (`opencv` or `retinaface`, default `opencv`) | `faces` list (box, color, name, distance, gender, emotion), `annotated_image` (base64 PNG), `width`, `height`, `message` |
| POST | `/ela` | form-data: `file` (image) | `heatmap_image` (base64 PNG), `score`, `note` |

`/ela` is error level analysis. It re-saves the image as a JPEG and shows where the compression doesn't match the rest of the picture. Edited or pasted-in areas often light up. It's a hint to look closer, not proof.

### Settings

- `ALLOWED_ORIGINS`: which websites may call the API, comma separated. Defaults to `*` (any). Set it to your Lovable site's URL once it's live.
- Put one photo per person in `faces_db/`, named after them (`Fadi.jpg`), for identity matching. Unmatched faces come back as `Unknown`.

### Deploy on Hugging Face Spaces (free)

1. Create a new Space at https://huggingface.co/new-space and choose **Docker** as the SDK.
2. Push this repo's files to the Space (or connect it with a GitHub Action). The `Dockerfile` already uses port 7860.
3. This README already has the front matter Spaces needs (`sdk: docker`, `app_port: 7860`), so there's nothing to set.
4. Your API URL will be `https://<your-username>-<space-name>.hf.space`. Paste that into the Lovable site's settings.

The first build takes a while because it downloads the model weights.

## Streamlit app

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Changes in this branch

- Identity matching now works. Embeddings are normalized before comparing, and the threshold is DeepFace's own value for Facenet512 (1.04). Before, raw distances were around 20+, so the old threshold of 1.0 never matched anyone.
- The analysis code moved out of `page_loading.py` into `analysis_core.py`, so the API and Streamlit share it.
- Added `api.py`, `requirements-api.txt`, `Dockerfile` and `.gitignore`.
