"""Fit Selective 16K with the same 5,910 input files and authors as Boundary 8K.

Usage: python3 tools/hybrid/fit_selective.py CLI SAMPLE_DIRECTORY OUTPUT_JSON
SAMPLE_DIRECTORY contains fit/0000 ... fit/5909 from the Gutenberg sample.
"""
from pathlib import Path
import csv
import hashlib
import subprocess
import sys


def main(cli, directory, output):
    root = Path(__file__).resolve().parents[2]
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest = root / "doc/training/gutenberg-morphology/sample.csv"
    with manifest.open(newline="") as f:
        sample = list(csv.DictReader(f))
    digest = hashlib.sha256()
    for row in sample:
        source = Path(directory) / row["file"]
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"Sample mismatch for {source}")
        digest.update(content)
    print(f"Verified {len(sample)} books, sample SHA-256 {digest.hexdigest()}", flush=True)
    subprocess.run(
        [
            str(Path(cli).resolve()), "train-tokenizer", "--algorithm", "hybrid-selective",
            "--file", ",".join(r["file"] for r in sample),
            "--authors", ",".join(r["author_id"] for r in sample),
            "--output", str(output),
        ],
        cwd=directory, check=True,
    )
    print("Tokenizer SHA-256", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
