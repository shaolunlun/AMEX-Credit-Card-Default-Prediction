"""Download the raw data with the Kaggle CLI.

    uv run python -m amex.download              # train.parquet + train_labels.csv
    uv run python -m amex.download --with-test  # also the unlabelled test.parquet (3.3 GB)

Needs a Kaggle API token (~/.kaggle/access_token) and the competition rules accepted.
The data is never committed: Kaggle's rules forbid redistributing it.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from amex.config import load_config, path


def _kaggle_exe() -> str:
    exe = shutil.which("kaggle") or shutil.which("kaggle", path=str(Path(sys.executable).parent))
    if exe is None:
        sys.exit("Kaggle CLI not found. Run `uv sync` first.")
    return exe


def _unzip_member(zip_path: Path, member: str, dest: Path) -> None:
    """Extract one named member only (never trust arbitrary paths inside a downloaded zip)."""
    with zipfile.ZipFile(zip_path) as zf:
        if member not in zf.namelist():
            sys.exit(f"{zip_path.name} does not contain {member}: {zf.namelist()}")
        with zf.open(member) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)
    zip_path.unlink()


def _fetch(args: list[str], target: Path) -> None:
    if target.exists():
        print(f"[skip] {target.name} already present ({target.stat().st_size / 1e9:.2f} GB)")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {target.name} -> {target.parent}")
    subprocess.run([_kaggle_exe(), *args, "-f", target.name, "-p", str(target.parent)], check=True)
    zipped = target.parent / f"{target.name}.zip"
    if zipped.exists():
        _unzip_member(zipped, target.name, target)
    if not target.exists():
        sys.exit(f"Download finished but {target} is missing.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-test", action="store_true", help="also download the unlabelled test.parquet")
    opts = parser.parse_args()

    cfg = load_config()["kaggle"]
    _fetch(["datasets", "download", cfg["parquet_dataset"]], path("train_parquet"))
    _fetch(["competitions", "download", cfg["competition"]], path("labels_csv"))
    if opts.with_test:
        _fetch(["datasets", "download", cfg["parquet_dataset"]], path("test_parquet"))
    print("Done.")


if __name__ == "__main__":
    main()
