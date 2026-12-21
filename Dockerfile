# Container for the Visual Detection API (works on Hugging Face Spaces).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    DEEPFACE_HOME=/home/user/.deepface_cache
WORKDIR /home/user/app

COPY --chown=user requirements-api.txt .
RUN pip install --no-cache-dir --user -r requirements-api.txt

COPY --chown=user . .

# Download the model weights at build time so the first request is fast
RUN python -c "from deepface import DeepFace; DeepFace.build_model('Facenet512'); DeepFace.build_model('Emotion', task='facial_attribute'); DeepFace.build_model('Gender', task='facial_attribute')" || true

EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
