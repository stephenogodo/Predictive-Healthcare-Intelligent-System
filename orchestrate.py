#!/usr/bin/env python3
"""
Single entry point for building and running the PHIP dashboard via Docker
Desktop. Fully self-contained -- this project does not depend on any
other project.

This is a thin, friendlier wrapper around `docker compose` so you don't
need to remember compose syntax day to day. Docker Desktop must be
installed and running before using this script.

Usage:
    python orchestrate.py up        # build (if needed) and start the dashboard
    python orchestrate.py build     # (re)build the image without starting it
    python orchestrate.py down      # stop and remove the container
    python orchestrate.py status    # show whether the container is running
    python orchestrate.py logs      # follow container logs

Dashboard, once up: http://localhost:8501
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

COMPOSE_FILE = Path(__file__).resolve().parent / "docker-compose.yml"


def check_docker_available() -> None:
    if shutil.which("docker") is None:
        print("[ERROR] Docker was not found on PATH. Install Docker Desktop first: https://www.docker.com/products/docker-desktop/")
        sys.exit(1)
    result = subprocess.run(["docker", "info"], capture_output=True)
    if result.returncode != 0:
        print("[ERROR] Docker Desktop doesn't seem to be running. Start Docker Desktop and try again.")
        sys.exit(1)


def compose(*args: str) -> None:
    if not COMPOSE_FILE.exists():
        print(f"[ERROR] {COMPOSE_FILE.name} not found next to this script at {COMPOSE_FILE.parent}")
        sys.exit(1)
    command = ["docker", "compose", "-f", str(COMPOSE_FILE), *args]
    result = subprocess.run(command)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single entry point for running the PHIP dashboard via Docker Desktop.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("up", help="Build (if needed) and start the dashboard.")
    sub.add_parser("build", help="(Re)build the image without starting it.")
    sub.add_parser("down", help="Stop and remove the container.")
    sub.add_parser("status", help="Show whether the container is running.")
    sub.add_parser("logs", help="Follow container logs.")

    args = parser.parse_args()
    check_docker_available()

    if args.action == "up":
        compose("up", "--build", "-d")
        print("\nDashboard: http://localhost:8501")
        print("Run 'python orchestrate.py logs' to watch startup, or 'python orchestrate.py down' to stop.")
    elif args.action == "build":
        compose("build")
    elif args.action == "down":
        compose("down")
    elif args.action == "status":
        compose("ps")
    elif args.action == "logs":
        compose("logs", "-f")


if __name__ == "__main__":
    main()
