#!/usr/bin/env python3
"""
Single entry point for running the Predictive Healthcare Intelligent
System (PHIP) project end-to-end: trains the models (if needed) and
launches the Streamlit dashboard.

Usage:
    python run_pipeline.py                     # train only what's missing, then launch dashboard
    python run_pipeline.py --train              # force-retrain both models, then launch dashboard
    python run_pipeline.py --train --no-dashboard   # force-retrain, don't launch the dashboard
    python run_pipeline.py --no-dashboard        # ensure models exist (train if missing), skip dashboard
    python run_pipeline.py --readmission-only    # only touch the readmission model
    python run_pipeline.py --ed-only             # only touch the ED forecasting model
    python run_pipeline.py --port 8502           # serve the dashboard on a specific port

Note: a model trained in one Python/OS environment is not guaranteed to
load cleanly in another, even with matching library versions -- if the
dashboard fails with an XGBoostError while loading a committed model,
rerun with --train to retrain natively on this machine first.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

READMISSION_MODEL_PATH = PROJECT_ROOT / "models" / "readmission_model.pkl"
ED_FORECAST_MODEL_PATH = PROJECT_ROOT / "models" / "ed_forecast_model.pkl"


def run_step(description: str, command: list[str]) -> None:
    print(f"\n{'=' * 70}\n{description}\n{'=' * 70}")
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n[FAILED] {description} exited with code {result.returncode}. Stopping.")
        sys.exit(result.returncode)


def train_readmission_model() -> None:
    run_step(
        "Training readmission risk model",
        [sys.executable, "-m", "training_models.train_readmission_model"],
    )


def train_ed_forecast_model() -> None:
    run_step(
        "Training ED demand forecasting model",
        [sys.executable, "-m", "training_models.train_ed_forecast"],
    )


def launch_dashboard(port: int) -> None:
    print(f"\n{'=' * 70}\nLaunching Streamlit dashboard on port {port}\n{'=' * 70}")
    print(f"Open http://localhost:{port} in your browser. Press Ctrl+C in this terminal to stop.\n")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
            "--server.port", str(port),
            "--server.address", "0.0.0.0",
            "--server.headless", "true",
        ],
        cwd=PROJECT_ROOT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the PHIP project end-to-end: train models and launch the dashboard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Force-retrain models even if a saved model already exists.",
    )
    parser.add_argument(
        "--no-dashboard", action="store_true",
        help="Don't launch the dashboard after training (or after confirming models exist).",
    )
    parser.add_argument(
        "--readmission-only", action="store_true",
        help="Only train/use the readmission model, skip the ED forecasting model.",
    )
    parser.add_argument(
        "--ed-only", action="store_true",
        help="Only train/use the ED forecasting model, skip the readmission model.",
    )
    parser.add_argument(
        "--port", type=int, default=8501,
        help="Port to serve the dashboard on (default: 8501).",
    )
    args = parser.parse_args()

    if args.readmission_only and args.ed_only:
        parser.error("--readmission-only and --ed-only cannot be used together.")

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

    if not args.no_dashboard:
        launch_dashboard(args.port)
    else:
        print("\nDone. Skipping dashboard launch (--no-dashboard was set).")


if __name__ == "__main__":
    main()
