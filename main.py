"""
Mobile Fraud Detection AI — Project Entry Point

Runs the complete pipeline end-to-end:
  Step 1:  Data generation (CDR + transactions)
  Step 2:  ETL pipeline (normalize, validate, enrich)
  Step 3:  Feature engineering (velocity, geo, behavioral, graph proxy)
  Step 4:  Classical ML training (IsolationForest, LOF, OneClassSVM)
  Step 5:  Autoencoder training (PyTorch, 50 epochs)
  Step 6:  Fraud graph construction (CALLED + TRANSFERRED + SAME_TOWER)
  Step 7:  GraphSAGE training (custom scatter_add implementation)
  Step 8:  Dashboard generation (8 plots)
  Step 9:  Monitoring cycle (PSI drift + KL divergence)
  Step 10: Test suite (pytest)

Usage:
    python main.py                    # Full pipeline
    python main.py --step 3           # Run from step 3
    python main.py --step 4 --end 7   # Run steps 4-7 only
    python main.py --api              # Start API server only
"""

import argparse
import subprocess
import sys
import time
import os
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Pipeline Steps
# ---------------------------------------------------------------------------

PIPELINE_STEPS: List[Tuple[int, str, str]] = [
    (1,  "Data Generation",       "src/data_generation/generate_dataset.py"),
    (2,  "ETL Pipeline",          "src/etl/etl_pipeline.py"),
    (3,  "Feature Engineering",   "src/features/feature_engineering.py"),
    (4,  "Classical ML Training", "src/models/classical/train_classical.py"),
    (5,  "Autoencoder Training",  "src/models/autoencoder/autoencoder.py"),
    (6,  "Build Fraud Graph",     "src/models/gnn/build_graph.py"),
    (7,  "GraphSAGE Training",    "src/models/gnn/train_gnn.py"),
    (8,  "Generate Dashboards",   "src/dashboards/generate_plots.py"),
    (9,  "Monitoring Cycle",      "src/monitoring/monitor.py --once"),
    (10, "Run Test Suite",        None),  # handled separately
]


def run_step(step_num: int, name: str, script: str) -> bool:
    """
    Execute a single pipeline step.

    Args:
        step_num: Step number for display
        name: Human-readable step name
        script: Python script path (with optional args)

    Returns:
        True if step succeeded, False otherwise
    """
    print(f"\n{'=' * 60}")
    print(f"  STEP {step_num}: {name}")
    print(f"{'=' * 60}")

    if script is None:
        # Test suite step
        return run_tests()

    cmd = [sys.executable] + script.split()
    t0 = time.time()
    result = subprocess.run(
        cmd,
        env={**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"},
    )
    elapsed = time.time() - t0

    if result.returncode == 0:
        print(f"\nOK Step {step_num} complete ({elapsed:.1f}s)")
        return True
    else:
        print(f"\nERROR Step {step_num} FAILED (exit code {result.returncode})")
        return False


def run_tests() -> bool:
    """Run the pytest test suite."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        env={**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"},
    )
    return result.returncode == 0


def start_api() -> None:
    """Start the FastAPI server."""
    print("\n" + "=" * 60)
    print("  Starting Fraud Detection API")
    print("=" * 60)
    print("  API: http://localhost:8000")
    print("  Docs: http://localhost:8000/docs")
    print("  Health: http://localhost:8000/health")
    print("  Metrics: http://localhost:8000/metrics")
    print("\nPress Ctrl+C to stop.\n")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "src.api.fraud_api:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--workers", "1",
        "--reload",
    ], env={**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"})


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Mobile Fraud Detection AI — Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--step", type=int, default=1,
        help="Start from this step number (default: 1)",
    )
    parser.add_argument(
        "--end", type=int, default=10,
        help="End at this step number (inclusive, default: 10)",
    )
    parser.add_argument(
        "--api", action="store_true",
        help="Start the FastAPI server",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all pipeline steps and exit",
    )
    args = parser.parse_args()

    if args.list:
        print("\nPipeline Steps:")
        for num, name, script in PIPELINE_STEPS:
            script_display = script if script else "[pytest]"
            print(f"  {num:2d}. {name:<28s}  {script_display}")
        return

    if args.api:
        start_api()
        return

    # Run pipeline
    print("\n" + "=" * 60)
    print("  Mobile Fraud Detection AI")
    print("  Running pipeline steps", args.step, "to", args.end)
    print("=" * 60)

    t_start = time.time()
    failed_steps = []

    for step_num, name, script in PIPELINE_STEPS:
        if step_num < args.step or step_num > args.end:
            continue
        success = run_step(step_num, name, script)
        if not success:
            failed_steps.append(step_num)
            print(f"\nPipeline stopped at step {step_num}. Fix errors above and re-run.")
            break

    elapsed_total = time.time() - t_start
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Total time: {elapsed_total:.1f}s")
    if failed_steps:
        print(f"  FAILED steps: {failed_steps}")
        sys.exit(1)
    else:
        print("  All steps passed!")
        print("\n  Next: python main.py --api   (start the API server)")


if __name__ == "__main__":
    main()
