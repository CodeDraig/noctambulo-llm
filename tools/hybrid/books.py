"""Reproduce the tokenizer comparison from the 24 original Gutenberg downloads.

Usage: python3 tools/hybrid/books.py RAW_DIRECTORY NEW_DIRECTORY
Each input is named GUTENBERG_ID.txt, e.g. 1400.txt. Read only local files.
"""
from hashlib import sha256
from pathlib import Path
import re
import sys


TRAIN = (1400, 1260, 174, 76, 158, 345, 2554, 55)
# Zero-based, half-open line slices of the unwrapped texts in the original
# English BPE comparison. Some files are collections containing shorter works.
TEST = {
    17192: (669, 794), 2148: (9250, 9452), 1952: (5, None), 46: (34, None),
    43: (29, None), 11: (29, None), 1524: (75, None), 64317: (31, None),
    84: (41, None), 1661: (23, None), 1342: (672, 14517), 98: (70, None),
    2701: (304, None), 135: (1076, 72788), 2600: (797, None), 10: (78, None),
}


def prepare(path, book):
    text = path.read_text(encoding="utf-8-sig")
    start = re.search(r"(?im)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*", text)
    end = re.search(r"(?im)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG", text)
    if not start or not end or start.end() >= end.start():
        raise ValueError(f"Missing wrappers in {path}")
    body = text[start.end():end.start()].strip()
    if book in TEST:
        body = "\n".join(body.splitlines()[slice(*TEST[book])])
        body = re.sub(r"\[Illustration[^\]]*?\]", "", body, flags=re.S | re.I)
        if book == 10:
            body = re.sub(r"\b\d+:\d+\b\s*", "", body)
    return "".join(" ".join(p.split()) + "\n"
                   for p in re.split(r"\n\s*\n", body.strip()) if p.strip()).encode()


def check(label, data, expected):
    digest = sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"{label} differs from the original comparison (SHA-256 {digest})")
    print(label, len(data), digest)


def main(raw, dest):
    paths = {i: raw / f"{i}.txt" for i in (*TRAIN, *TEST)}
    test_order = sorted(TEST, key=lambda i: paths[i].name)
    check("Raw test books", b"".join(paths[i].read_bytes() for i in test_order),
          "fe4830f8d63e854e41556e8dde86a4e98fd20d648511725ed114524bea03b108")
    texts = {i: prepare(path, i) for i, path in paths.items()}
    fit = b"".join(texts[i] for i in TRAIN)
    check("Training books", fit,
          "74666d3cbfa3f0d0bc01c904f1a21da1479fbc88b10b6a3544a4c0fe975854e2")
    check("Selected texts", b"".join(texts[i] for i in test_order),
          "66afbad770c835aeff19c50bedc7b1fbcf74f91c097086af8ed651e863170d2f")
    dest.mkdir()
    (dest / "fit.txt").write_bytes(fit)
    for name, ids in [("books", TRAIN), ("text", TEST)]:
        (dest / name).mkdir()
        for i in ids:
            (dest / name / f"{i}.txt").write_bytes(texts[i])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
