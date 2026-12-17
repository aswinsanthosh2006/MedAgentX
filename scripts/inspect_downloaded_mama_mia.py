#!/usr/bin/env python3
"""
Read-only audit of the locally downloaded MAMA-MIA dataset and nnU-Net model.

Run from E:\\Medagentx:
    .\\.venv\\Scripts\\python.exe .\\scripts\\inspect_downloaded_mama_mia.py

Optional deeper gzip integrity check:
    .\\.venv\\Scripts\\python.exe .\\scripts\\inspect_downloaded_mama_mia.py --deep-gzip --max-cases 5
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

try:
    import nibabel as nib
except ImportError:
    print("ERROR: nibabel is not installed in this Python environment.")
    print("Activate the project's venv and install nibabel if needed.")
    sys.exit(1)


ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "data" / "raw" / "MAMA-MIA" / "images"
MODEL_ROOT = (
    ROOT
    / "models"
    / "nnunet"
    / "full_image_dce_mri_tumor_segmentation"
)
OUTPUT_ROOT = ROOT / "outputs" / "logs"
OUTPUT_FILE = OUTPUT_ROOT / "mama_mia_local_audit.txt"

EXPECTED_CHANNELS = ["0000", "0001", "0002", "0003", "0004"]

CANDIDATE_CASES = [
    "DUKE_001",
    "DUKE_002",
    "DUKE_005",
    "DUKE_009",
    "DUKE_010",
    "DUKE_019",
]


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def get_case_id(path: Path) -> str:
    """
    Return the case folder name for the usual layout:
    images/DUKE_001/DUKE_001_0000.nii.gz
    """
    return path.parent.name


def channel_number(path: Path) -> str | None:
    name = path.name
    if not name.endswith(".nii.gz"):
        return None

    stem = name[:-7]
    if "_" not in stem:
        return None

    suffix = stem.rsplit("_", 1)[-1]
    return suffix if suffix.isdigit() else None


def get_nifti_header(path: Path) -> dict:
    """Read the NIfTI header and affine without loading the entire volume."""
    result = {
        "path": str(path),
        "ok": False,
        "shape": None,
        "spacing": None,
        "orientation": None,
        "affine": None,
        "error": None,
    }

    try:
        image = nib.load(str(path))
        result["shape"] = tuple(int(x) for x in image.shape)
        result["spacing"] = tuple(
            round(float(x), 5) for x in image.header.get_zooms()
        )
        result["orientation"] = tuple(
            str(x) for x in nib.aff2axcodes(image.affine)
        )
        result["affine"] = image.affine.tolist()
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def check_gzip(path: Path) -> tuple[bool, str]:
    """Read the complete compressed file to verify its gzip trailer/CRC."""
    try:
        with gzip.open(path, "rb") as stream:
            while stream.read(8 * 1024 * 1024):
                pass
        return True, "OK"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def find_nifti_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path for path in root.rglob("*.nii.gz") if path.is_file()
    )


def inspect_dataset(
    data_root: Path,
    deep_gzip: bool,
    max_cases: int | None,
    log: list[str],
) -> None:
    log.append("\n" + "=" * 72)
    log.append("MAMA-MIA LOCAL DATASET AUDIT")
    log.append("=" * 72)
    log.append(f"Dataset path: {data_root}")

    if not data_root.exists():
        log.append("ERROR: Dataset directory does not exist.")
        log.append(
            "Check the download location and the folder structure."
        )
        return

    files = find_nifti_files(data_root)
    total_bytes = sum(file_size(path) for path in files)

    log.append(f"NIfTI files found: {len(files):,}")
    log.append(f"Total compressed size: {human_size(total_bytes)}")
    log.append(f"Deep gzip check: {'ENABLED' if deep_gzip else 'DISABLED'}")

    cases: dict[str, list[Path]] = {}
    for path in files:
        case_id = get_case_id(path)
        cases.setdefault(case_id, []).append(path)

    log.append(f"Case folders containing NIfTI files: {len(cases):,}")

    count_distribution = Counter(len(paths) for paths in cases.values())
    log.append("\nFiles per case folder:")
    for count, number in sorted(count_distribution.items()):
        log.append(f"  {count} file(s): {number} case folder(s)")

    complete = []
    incomplete = []

    for case_id, paths in sorted(cases.items()):
        channels = {
            channel_number(path)
            for path in paths
            if channel_number(path) is not None
        }

        missing = sorted(set(EXPECTED_CHANNELS) - channels)
        if not missing:
            complete.append(case_id)
        else:
            incomplete.append((case_id, missing))

    log.append(
        f"\nFolders with all five numbered channels: {len(complete):,}"
    )
    log.append(
        f"Folders missing one or more expected channels: "
        f"{len(incomplete):,}"
    )

    if incomplete:
        log.append("\nFirst 30 potentially incomplete case folders:")
        for case_id, missing in incomplete[:30]:
            log.append(
                f"  {case_id}: missing channel(s) "
                + ", ".join(missing)
            )

    log.append("\nCandidate-case inspection:")
    for case_id in CANDIDATE_CASES:
        case_files = sorted(
            path for path in data_root.rglob("*.nii.gz")
            if get_case_id(path) == case_id
        )

        log.append(f"\n  {case_id}:")
        if not case_files:
            log.append("    NOT FOUND in the current local dataset.")
            continue

        present_channels = sorted(
            channel_number(path)
            for path in case_files
            if channel_number(path) is not None
        )
        missing = sorted(set(EXPECTED_CHANNELS) - set(present_channels))

        log.append(f"    Files found: {len(case_files)}")
        log.append(f"    Numbered channels present: {present_channels}")
        log.append(f"    Missing expected channels: {missing or 'None'}")

        headers = []
        for path in case_files:
            header = get_nifti_header(path)
            headers.append((path, header))

            log.append(
                f"    {path.name}: "
                f"{'OK' if header['ok'] else 'HEADER ERROR'}"
            )

            if header["ok"]:
                log.append(f"      Shape: {header['shape']}")
                log.append(f"      Spacing: {header['spacing']}")
                log.append(f"      Orientation: {header['orientation']}")
            else:
                log.append(f"      Error: {header['error']}")

        valid_headers = [
            (path, header)
            for path, header in headers
            if header["ok"]
        ]

        if len(valid_headers) > 1:
            first_shape = valid_headers[0][1]["shape"]
            first_affine = valid_headers[0][1]["affine"]

            same_shape = all(
                header["shape"] == first_shape
                for _, header in valid_headers
            )

            import numpy as np

            same_affine = all(
                np.allclose(
                    np.asarray(header["affine"]),
                    np.asarray(first_affine),
                    atol=1e-4,
                )
                for _, header in valid_headers
            )

            log.append(f"    All valid shapes match: {same_shape}")
            log.append(f"    All valid affines match: {same_affine}")

    if deep_gzip:
        log.append("\nDeep gzip integrity check:")
        selected_cases = sorted(cases)

        if max_cases is not None:
            selected_cases = selected_cases[:max_cases]

        selected_files = [
            path
            for case_id in selected_cases
            for path in cases[case_id]
        ]

        log.append(
            f"Checking {len(selected_files)} files "
            f"from {len(selected_cases)} sorted case folders."
        )

        good = 0
        bad = 0

        for index, path in enumerate(selected_files, start=1):
            ok, message = check_gzip(path)
            if ok:
                good += 1
            else:
                bad += 1
                log.append(f"  FAILED: {path}: {message}")

            if index % 10 == 0 or index == len(selected_files):
                log.append(
                    f"  Progress: {index}/{len(selected_files)} "
                    f"| valid={good} | failed={bad}"
                )

        log.append(f"Deep gzip result: valid={good}, failed={bad}")
    else:
        log.append(
            "\nNOTE: Header checks do not prove every compressed file "
            "is complete. Use --deep-gzip to read selected files fully."
        )


def inspect_model(model_root: Path, log: list[str]) -> None:
    log.append("\n" + "=" * 72)
    log.append("NNUNET MODEL AUDIT")
    log.append("=" * 72)
    log.append(f"Model path: {model_root}")

    if not model_root.exists():
        log.append("ERROR: Model directory does not exist.")
        return

    for filename in ("dataset.json", "plans.json"):
        path = model_root / filename
        log.append(f"\n{filename}:")

        if not path.exists():
            log.append("  NOT FOUND")
            continue

        try:
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)

            if filename == "dataset.json":
                log.append(
                    f"  Name: {data.get('name', data.get('dataset_name'))}"
                )
                log.append(f"  Channels: {data.get('channel_names')}")
                log.append(f"  Labels: {data.get('labels')}")
                log.append(f"  numTraining: {data.get('numTraining')}")
                log.append(
                    f"  File ending: {data.get('file_ending')}"
                )
            else:
                log.append(
                    f"  Dataset name: {data.get('dataset_name')}"
                )
                log.append(f"  Plans name: {data.get('plans_name')}")
                log.append(
                    f"  Configurations: "
                    f"{list(data.get('configurations', {}).keys())}"
                )

                for name, config in data.get(
                    "configurations", {}
                ).items():
                    log.append(
                        f"  {name}: patch_size="
                        f"{config.get('patch_size')}, "
                        f"spacing={config.get('spacing')}"
                    )

        except Exception as exc:
            log.append(f"  ERROR reading JSON: {exc}")

    log.append("\nFold/checkpoint files:")
    for fold in range(5):
        fold_dir = model_root / f"fold_{fold}"
        checkpoint = fold_dir / "checkpoint_final.pth"

        if checkpoint.exists():
            log.append(
                f"  fold_{fold}: FOUND "
                f"({human_size(file_size(checkpoint))})"
            )
        else:
            log.append(f"  fold_{fold}: checkpoint_final.pth NOT FOUND")

    log.append(
        "\nImportant: This script does not load model weights or run "
        "inference. Dataset channel semantics must be verified against "
        "the dataset documentation and model training setup."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only local MAMA-MIA and nnU-Net audit."
    )
    parser.add_argument(
        "--deep-gzip",
        action="store_true",
        help="Read selected compressed NIfTI files fully to test gzip CRC.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Limit deep gzip checking to the first N sorted case folders.",
    )
    args = parser.parse_args()

    started = time.time()
    log = [
        "MEDAGENT-X DATASET AUDIT",
        f"Workspace: {ROOT}",
        f"Python: {sys.version.split()[0]}",
        f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    ]

    inspect_dataset(
        DATA_ROOT,
        deep_gzip=args.deep_gzip,
        max_cases=args.max_cases,
        log=log,
    )
    inspect_model(MODEL_ROOT, log)

    log.append(f"\nElapsed time: {time.time() - started:.1f} seconds")

    report = "\n".join(log)
    print(report)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(report, encoding="utf-8")

    print(f"\nAudit report saved to: {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
