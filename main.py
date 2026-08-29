#!/usr/bin/env python3
"""
THE single entry point for the PHIP project: trains any missing
models, then exposes the readmission model however you choose --
running locally on this machine or inside Docker, via the Streamlit
dashboard or a FastAPI REST service with Swagger docs.

This is also literally what runs inside the Docker container itself
(the Dockerfile's ENTRYPOINT) -- there's no separate in-container
script. From inside a container, "local vs Docker" isn't a meaningful
question -- a container is just a Python process in some filesystem,
same as running locally. docker-compose.yml always invokes this script
with --where local --expose <mode> explicitly, so it never needs to
prompt inside a container.

Usage:
    python main.py                                    # prompts interactively for both choices
    python main.py --where local --expose streamlit    # skip the prompts
    python main.py --where docker --expose fastapi     # build/start the FastAPI container (the actual
                                                         # train+serve work happens inside it, via this
                                                         # same script, invoked with --where local)
    python main.py --train                             # force-retrain before serving
    python main.py --port 8080                         # serve on a specific port
    python main.py --readmission-only / --ed-only       # local only: train/serve just one model
    python main.py --no-serve                           # local only: train (if needed), don't serve

    python main.py docker up [streamlit|fastapi]        # direct Docker management, no train/serve prompts
    python main.py docker down
    python main.py docker logs [streamlit|fastapi]
    python main.py docker status
    python main.py docker build

Note: a model trained in one Python/OS environment is not guaranteed to
load cleanly in another -- if a served model fails with an XGBoostError
while loading a committed model, rerun with --train to retrain natively.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
READMISSION_MODEL_PATH = PROJECT_ROOT / "models" / "readmission_model.pkl"
ED_FORECAST_MODEL_PATH = PROJECT_ROOT / "models" / "ed_forecast_model.pkl"
COMPOSE_FILE = PROJECT_ROOT / "docker-compose.yml"

DOCKER_SERVICES = {
    "streamlit": {"compose_name": "phip", "url": "http://localhost:8501"},
    "fastapi": {"compose_name": "phip-api", "url": "http://localhost:8000/docs"},
}


# ============================================================
# LOCAL: TRAIN + SERVE (this is also what runs inside the container)
# ============================================================

def run_step(description, command):
    print(f"\n{'=' * 70}\n{description}\n{'=' * 70}")
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n[FAILED] {description} exited with code {result.returncode}. Stopping.")
        sys.exit(result.returncode)


def train_readmission_model():
    run_step(
        "Training readmission risk model",
        [sys.executable, "-m", "training_models.train_readmission_model"],
    )


def train_ed_forecast_model():
    run_step(
        "Training ED demand forecasting model",
        [sys.executable, "-m", "training_models.train_ed_forecast"],
    )


def launch_dashboard(port):
    print(f"\n{'=' * 70}\nLaunching Streamlit dashboard on port {port}\n{'=' * 70}")
    print(f"Open http://localhost:{port} in your browser. Press Ctrl+C in this terminal to stop.\n")
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
                "--server.port", str(port),
                "--server.address", "0.0.0.0",
                "--server.headless", "true",
            ],
            cwd=PROJECT_ROOT,
        )
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
    if result.returncode != 0:
        print(f"\n[FAILED] Streamlit exited with code {result.returncode}.")
    sys.exit(result.returncode)


def launch_fastapi(port):
    print(f"\n{'=' * 70}\nLaunching FastAPI service on port {port}\n{'=' * 70}")
    print(f"Swagger docs at http://localhost:{port}/docs. Press Ctrl+C in this terminal to stop.\n")
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "uvicorn", "app.api:app",
                "--host", "0.0.0.0",
                "--port", str(port),
            ],
            cwd=PROJECT_ROOT,
        )
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
    if result.returncode != 0:
        print(f"\n[FAILED] uvicorn exited with code {result.returncode}.")
    sys.exit(result.returncode)


def train_and_serve_locally(args):
    if args.readmission_only and args.ed_only:
        print("[ERROR] --readmission-only and --ed-only cannot be used together.")
        sys.exit(2)
    if args.expose == "fastapi" and args.ed_only:
        print("[ERROR] --expose fastapi only exposes the readmission model -- incompatible with --ed-only.")
        sys.exit(2)

    do_readmission = not args.ed_only
    do_ed = not args.readmission_only

    if do_readmission and (args.train or not READMISSION_MODEL_PATH.exists()):
        train_readmission_model()
    elif do_readmission:
        print(f"[skip] Readmission model already exists at {READMISSION_MODEL_PATH.relative_to(PROJECT_ROOT)} (use --train to force a retrain)")

    if do_ed and (args.train or not ED_FORECAST_MODEL_PATH.exists()):
        train_ed_forecast_model()
    elif do_ed:
        print(f"[skip] ED forecast model already exists at {ED_FORECAST_MODEL_PATH.relative_to(PROJECT_ROOT)} (use --train to force a retrain)")

    missing = []
    if do_readmission and not READMISSION_MODEL_PATH.exists():
        missing.append(str(READMISSION_MODEL_PATH.relative_to(PROJECT_ROOT)))
    if do_ed and not ED_FORECAST_MODEL_PATH.exists():
        missing.append(str(ED_FORECAST_MODEL_PATH.relative_to(PROJECT_ROOT)))
    if missing:
        print("\n[ERROR] Expected model file(s) still missing after training step:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)

    if args.no_serve:
        print("\nDone. Skipping serving (--no-serve was set).")
        return

    port = args.port or (8501 if args.expose == "streamlit" else 8000)

    if args.expose == "fastapi":
        launch_fastapi(port)
    else:
        launch_dashboard(port)


# ============================================================
# DOCKER: build/start containers on the HOST (absorbed from orchestrate.py)
# ============================================================

def check_docker_available():
    if shutil.which("docker") is None:
        print("[ERROR] Docker was not found on PATH. Install Docker Desktop first: https://www.docker.com/products/docker-desktop/")
        sys.exit(1)
    result = subprocess.run(["docker", "info"], capture_output=True)
    if result.returncode != 0:
        print("[ERROR] Docker Desktop doesn't seem to be running. Start Docker Desktop and try again.")
        sys.exit(1)


def compose(*compose_args):
    if not COMPOSE_FILE.exists():
        print(f"[ERROR] {COMPOSE_FILE.name} not found next to this script at {COMPOSE_FILE.parent}")
        sys.exit(1)
    command = ["docker", "compose", "-f", str(COMPOSE_FILE), *compose_args]
    result = subprocess.run(command)
    if result.returncode != 0:
        sys.exit(result.returncode)


def resolve_docker_service(name):
    if name is None:
        return []
    return [DOCKER_SERVICES[name]["compose_name"]]


def docker_up(service):
    check_docker_available()
    services = resolve_docker_service(service)
    compose("up", "--build", "-d", *services)
    targets = [service] if service else list(DOCKER_SERVICES.keys())
    print()
    for key in targets:
        print(f"{key}: {DOCKER_SERVICES[key]['url']}")
    print("\nRun 'python main.py docker logs' to watch startup, or 'python main.py docker down' to stop.")


def docker_down():
    check_docker_available()
    compose("down")


def docker_status():
    check_docker_available()
    compose("ps")


def docker_build():
    check_docker_available()
    compose("build")


def docker_logs(service):
    check_docker_available()
    services = resolve_docker_service(service)
    compose("logs", "-f", *services)


# ============================================================
# CLI
# ============================================================

def ask_choice(prompt, options):
    print(f"\n{prompt}")
    keys = list(options.keys())
    for i, key in enumerate(keys, start=1):
        print(f"  {i}) {options[key]}")
    while True:
        try:
            raw = input(f"Enter choice [1-{len(keys)}]: ").strip()
        except EOFError:
            print(
                "\n[ERROR] No more input available to answer this prompt (e.g. "
                "running inside a container with nothing attached to stdin). "
                "Pass --where/--expose explicitly instead of relying on the "
                "interactive prompts."
            )
            sys.exit(2)
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            return keys[int(raw) - 1]
        print(f"Please enter a number between 1 and {len(keys)}.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="THE single entry point for the PHIP project.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--where", choices=["local", "docker"], help="Run locally, or via Docker.")
    parser.add_argument("--expose", choices=["streamlit", "fastapi"], help="Streamlit dashboard, or FastAPI REST service.")
    parser.add_argument("--train", action="store_true", help="Force-retrain before serving.")
    parser.add_argument("--no-serve", action="store_true", help="Train (if needed) but don't serve. Local only.")
    parser.add_argument("--port", type=int, help="Port to serve on.")
    parser.add_argument("--readmission-only", action="store_true", help="Local only: only train/serve the readmission model.")
    parser.add_argument("--ed-only", action="store_true", help="Local only: only train the ED forecasting model.")

    sub = parser.add_subparsers(dest="docker_command")
    docker_parser = sub.add_parser("docker", help="Direct Docker management -- no training/serving prompts.")
    docker_sub = docker_parser.add_subparsers(dest="docker_action", required=True)

    up_p = docker_sub.add_parser("up", help="Build (if needed) and start service(s).")
    up_p.add_argument("service", nargs="?", choices=["streamlit", "fastapi"])

    docker_sub.add_parser("down", help="Stop and remove all containers.")
    docker_sub.add_parser("status", help="Show what's running.")
    docker_sub.add_parser("build", help="(Re)build the image without starting anything.")

    logs_p = docker_sub.add_parser("logs", help="Follow container logs.")
    logs_p.add_argument("service", nargs="?", choices=["streamlit", "fastapi"])

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.docker_command == "docker":
        if args.docker_action == "up":
            docker_up(args.service)
        elif args.docker_action == "down":
            docker_down()
        elif args.docker_action == "status":
            docker_status()
        elif args.docker_action == "build":
            docker_build()
        elif args.docker_action == "logs":
            docker_logs(args.service)
        return

    where = args.where
    if where is None:
        where = ask_choice(
            "Where do you want to run this?",
            {"local": "Locally on this machine", "docker": "Docker"},
        )

    expose = args.expose
    if expose is None:
        expose = ask_choice(
            "How do you want to expose the model?",
            {"streamlit": "Streamlit dashboard", "fastapi": "FastAPI (Swagger docs)"},
        )

    print(f"\n{'=' * 70}\nRunning: {where} / {expose}\n{'=' * 70}")

    args.expose = expose

    if where == "local":
        train_and_serve_locally(args)
    else:
        if args.train:
            compose_name = DOCKER_SERVICES[expose]["compose_name"]
            print(
                f"[NOTE] --train isn't applied automatically for Docker. To force a "
                f"retrain inside the container, run:\n"
                f"    docker compose run --rm {compose_name} --where local --expose {expose} --train --no-serve"
            )
        docker_up(expose)


if __name__ == "__main__":
    main()