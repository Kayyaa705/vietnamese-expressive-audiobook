"""
run_pipeline.py
Master orchestrator CLI for the Vieneu Emotional TTS & M3 Adapter Local Pipeline.

Usage:
  python run_pipeline.py --all
  python run_pipeline.py --step 1,2
  python run_pipeline.py --step 3,4,5,6
"""

import sys
import time
import argparse
import subprocess

STEPS = {
    1: ("Build Unified Dataset (5 Datasets)", "01_build_dataset.py"),
    2: ("Train M3 Variational Adapter & Style Discriminator", "02_train_adapter.py"),
    3: ("Synthesize 168 Benchmark Samples", "03_synthesize_benchmark.py"),
    4: ("Evaluate Whisper ASR (WER / CER)", "04_evaluate_asr.py"),
    5: ("Extract Acoustic Dynamics (F0 Pitch, RMS Energy)", "05_acoustic_analysis.py"),
    6: ("Generate Visual Dashboard & Metrics Report", "06_dashboard.py"),
}


def run_step(step_num: int):
    if step_num not in STEPS:
        print(f"[ERROR] Invalid step number: {step_num}. Valid steps are 1 to 6.")
        return False

    name, script = STEPS[step_num]
    print("\n" + "="*75)
    print(f"  STEP {step_num}: {name} ({script})")
    print("="*75)

    start_time = time.time()
    cmd = [sys.executable, script]
    result = subprocess.run(cmd)
    elapsed = time.time() - start_time

    if result.returncode != 0:
        print(f"\n[FAILED] Step {step_num} exited with error code {result.returncode} after {elapsed:.1f}s.")
        return False
    else:
        print(f"\n[COMPLETED] Step {step_num} finished successfully in {elapsed:.1f}s.")
        return True


def main():
    parser = argparse.ArgumentParser(description="Vieneu Emotional TTS Local Pipeline Runner")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all pipeline steps (1 to 6) from start to finish."
    )
    parser.add_argument(
        "--step",
        type=str,
        default=None,
        help="Comma-separated list of step numbers to run (e.g. '1,2' or '3,4,5,6')."
    )

    args = parser.parse_args()

    if not args.all and args.step is None:
        parser.print_help()
        print("\nAvailable steps:")
        for k, (name, script) in STEPS.items():
            print(f"  {k}: {name} [{script}]")
        sys.exit(0)

    if args.all:
        selected_steps = list(STEPS.keys())
    else:
        try:
            selected_steps = [int(s.strip()) for s in args.step.split(",") if s.strip()]
        except ValueError:
            print("[ERROR] --step argument must contain comma-separated integers (e.g. --step 1,2,3).")
            sys.exit(1)

    print("\n" + "#"*75)
    print("       VIENEU EMOTIONAL TTS - LOCAL PIPELINE EXECUTION")
    print(f"       Steps to execute: {selected_steps}")
    print("#"*75)

    total_start = time.time()
    for s in selected_steps:
        success = run_step(s)
        if not success:
            print(f"\n[PIPELINE ABORTED] Stopping execution due to error in Step {s}.")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print("\n" + "#"*75)
    print(f"  ALL REQUESTED STEPS COMPLETED SUCCESSFULLY in {total_elapsed:.1f}s!")
    print("#"*75)


if __name__ == "__main__":
    main()
