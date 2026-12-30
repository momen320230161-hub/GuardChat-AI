from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = re.compile(
    r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
    r"(?<!\w)(?:u/|@)[\w-]+|(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)",
    re.IGNORECASE,
)


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text.replace("[linebreak]", "\n")).split())


def redact(text):
    return PRIVATE.sub("[redacted]", clean(text))


def digest(path):
    with path.open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream, "sha256").hexdigest()


def opaque(text):
    return sha256(text.encode()).hexdigest()[:24]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def file_manifest(directory, excluded=("manifest.json",)):
    return {
        p.relative_to(directory).as_posix(): digest(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name not in excluded
    }


def verify(directory, files):
    for rel, expected in files.items():
        path = (directory / rel).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Integrity check failed for {rel}")
