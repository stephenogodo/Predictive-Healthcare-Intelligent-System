# Predictive Healthcare Intelligent System (PHIP) -- container image
#
# Base image pinned to Python 3.12 to match the environment this pipeline
# was developed and verified against. Containerizing sidesteps the
# cross-platform model-loading issue documented in CHANGELOG.md/README.md --
# whatever host this runs on, the model is always trained and loaded inside
# this exact same environment.
FROM python:3.12-slim

# build-essential covers the (unlikely) case where a pinned package has no
# prebuilt wheel for this platform and needs to compile from source.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so this layer stays cached across rebuilds
# that only change application code, not requirements.txt.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

# run_pipeline.py trains any missing model, then launches the dashboard.
# Models are already committed to this repo, so a normal `docker run`
# skips straight to launching the dashboard. Pass --train (as extra
# container args) to force a fresh retrain inside this exact image.
ENTRYPOINT ["python", "run_pipeline.py"]
