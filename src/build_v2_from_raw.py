from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build final merged V2 dataset directly from raw sources."
    )
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to run each pipeline step.",
    )
    parser.add_argument(
        "--intermediate-root",
        default="v1",
        help="Intermediate merged dataset root (swimmer-only).",
    )
    parser.add_argument(
        "--output-root",
        default="v2",
        help="Final output dataset root after resplit.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Shared random seed for swimmer_img conversion and V2 resplit.",
    )
    return parser.parse_args()


def run_step(repo_root: Path, python_exe: str, script_path: str, args: list[str], title: str) -> None:
    command = [python_exe, script_path, *args]
    print(f"\n[STEP] {title}")
    print("[CMD] " + " ".join(command))
    result = subprocess.run(command, cwd=repo_root)
    if result.returncode != 0:
        raise RuntimeError(f"Step failed: {title}")


def main() -> int:
    args = parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        print(f"train/val/test ratio sum must be 1.0, got {ratio_sum}")
        return 1

    repo_root = Path(__file__).resolve().parents[1]

    try:
        # 1) compressed raw -> processed
        run_step(
            repo_root,
            args.python_exe,
            "src/data_process.py",
            [],
            "Convert compressed raw to processed",
        )

        # 2) swimmer_img raw -> processed
        run_step(
            repo_root,
            args.python_exe,
            "src/convert_swimmer_img.py",
            ["--seed", str(args.seed)],
            "Convert swimmer_img raw to processed",
        )

        # 3) merge swimmer-only -> intermediate (default v1)
        run_step(
            repo_root,
            args.python_exe,
            "src/merge_swimmer_only.py",
            ["--output-root", args.intermediate_root, "--target-class-name", "swimmer"],
            "Merge processed datasets into swimmer-only intermediate",
        )

        # 4) resplit intermediate -> final v2
        run_step(
            repo_root,
            args.python_exe,
            "src/resplit_dataset.py",
            [
                "--source-root",
                args.intermediate_root,
                "--output-root",
                args.output_root,
                "--train-ratio",
                str(args.train_ratio),
                "--val-ratio",
                str(args.val_ratio),
                "--test-ratio",
                str(args.test_ratio),
                "--seed",
                str(args.seed),
            ],
            "Resplit intermediate dataset and output final V2",
        )

    except RuntimeError as exc:
        print(exc)
        return 2

    print("\nPipeline completed successfully.")
    print(f"Final dataset: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
