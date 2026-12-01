FROM python:3.11-slim

# Install system audio libraries (libsndfile & ffmpeg)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python audio processing dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Carnatic AI engine, trained empirical models, benchmark presets, and web interface
COPY carnatic_ai/ ./carnatic_ai/
COPY benchmark_audio/ ./benchmark_audio/
COPY web_app.py .

# Ensure non-root Hugging Face Spaces user (UID 1000) can read everything
RUN chmod -R a+rX /app

# Standard cloud port (Hugging Face Spaces defaults to 7860, Render uses PORT)
ENV PORT=7860
EXPOSE 7860

CMD ["python", "web_app.py"]
