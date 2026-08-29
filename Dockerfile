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

EXPOSE 8501 8000

# main.py is THE single entry point -- also used for local and Docker
# host-side orchestration, but here it's just training-if-needed then
# serving. ENTRYPOINT is fixed; CMD supplies the default args used when
# docker-compose.yml (or `docker run`) doesn't override them -- always
# --where local, since from inside a container "local vs Docker" isn't
# a meaningful question. Models are already committed to this repo, so
# a normal run skips straight to serving. Pass --train (as extra args)
# to force a fresh retrain inside this exact image.
ENTRYPOINT ["python", "main.py"]
CMD ["--where", "local", "--expose", "streamlit"]
