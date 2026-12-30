import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import subprocess
from uuid import uuid4
from zipfile import ZipFile

import requests

from src.security.integrity import ROOT, digest, write_json

RAW = ROOT / "datasets/raw"
MANIFEST = ROOT / "datasets/manifests/inventory.json"
CAD = "https://zissou.infosci.cornell.edu/convokit/datasets/contextual-abuse/contextual-abuse.zip"
HX = "https://raw.githubusercontent.com/hate-alert/HateXplain"
QIAN = "https://codeload.github.com/jing-qian/A-Benchmark-Dataset-for-Learning-to-Intervene-in-Online-Hate-Speech/zip/75af629fba2d13e06c207c3bfffb4db6304ff835"
LABELS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")


def download(url, path, offline):
    if path.exists():
        return
    if offline:
        raise FileNotFoundError(path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    try:
        with requests.get(url, stream=True, timeout=(10, 45)) as response:
            response.raise_for_status()
            with temporary.open("xb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        # Exclusive link preserves an already acquired raw copy on concurrent runs.
        try:
            path.hardlink_to(temporary)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def archive_rows(path, name):
    with ZipFile(path) as archive, archive.open(name) as stream:
        yield from (json.loads(line) for line in stream)


def inspect_hx(path, splits_path):
    data = json.loads(path.read_text(encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8")) if splits_path.exists() else {}
    labels = Counter()
    rationale_rows = 0
    disagreements = 0
    for key, row in data.items():
        tokens = row["post_tokens"]
        votes = [item["label"] for item in row["annotators"]]
        masks = row["rationales"]
        if row["post_id"] != key or not tokens or not all(isinstance(x, str) for x in tokens):
            raise ValueError("Invalid HateXplain post")
        if len(votes) != 3 or set(votes) - {"normal", "hatespeech", "offensive"}:
            raise ValueError("Unexpected HateXplain labels")
        if any(set(mask) - {0, 1} for mask in masks):
            raise ValueError("Nonbinary HateXplain rationale")
        rationale_rows += bool(masks) and all(len(mask) == len(tokens) for mask in masks)
        ranked = Counter(votes).most_common()
        if ranked[0][1] >= 2:
            labels[ranked[0][0]] += 1
        else:
            disagreements += 1
    flat = [post for posts in splits.values() for post in posts]
    if len(flat) != len(set(flat)) or set(flat) - data.keys():
        raise ValueError("Invalid HateXplain split membership")
    return {"rows": len(data), "majority_labels": dict(labels), "no_majority": disagreements,
            "rows_with_aligned_masks": rationale_rows, "official_splits": {k: len(v) for k, v in splits.items()},
            "fields": sorted(next(iter(data.values()))),
            "context": "No aligned reply IDs or conversation timestamps in the public JSON."}


def inspect_qian(path):
    result = {}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".csv"):
                continue
            with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                if not {"id", "text", "hate_speech_idx", "response"} <= set(reader.fieldnames or []):
                    raise ValueError("Unexpected Qian CSV schema")
                result[Path(name).stem] = {"rows": sum(1 for _ in reader), "fields": reader.fieldnames}
        revision = archive.comment.decode("ascii")
    if set(result) != {"gab", "reddit"}:
        raise ValueError("Expected both Qian platforms")
    return {"platforms": result, "archive_revision": revision,
            "suitability": "Ordered intervention examples. No per-turn reply IDs, speakers or timestamps in the CSV schema."}


def inspect_jigsaw(path):
    def rows(archive, name):
        entries = {Path(member).name: member for member in archive.namelist()}
        if name in entries:
            with io.TextIOWrapper(archive.open(entries[name]), encoding="utf-8-sig") as stream:
                yield from csv.DictReader(stream)
            return
        inner = entries.get(name + ".zip")
        if inner is None:
            raise ValueError(f"Missing expected Jigsaw export file: {name}")
        with ZipFile(io.BytesIO(archive.read(inner))) as nested:
            member = next((member for member in nested.namelist() if Path(member).name == name), None)
            if member is None:
                raise ValueError(f"Missing expected Jigsaw CSV in {Path(inner).name}")
            with io.TextIOWrapper(nested.open(member), encoding="utf-8-sig") as stream:
                yield from csv.DictReader(stream)

    with ZipFile(path) as archive:
        train = test = invalid = 0
        positive_train, positive_test = Counter(dict.fromkeys(LABELS, 0)), Counter(dict.fromkeys(LABELS, 0))
        for row in rows(archive, "train.csv"):
            if not row.get("id") or "comment_text" not in row or any(row.get(k) not in {"0", "1"} for k in LABELS):
                raise ValueError("Invalid Jigsaw training schema")
            train += 1
            positive_train.update({name: int(row[name]) for name in LABELS})
        test_ids = {row["id"] for row in rows(archive, "test.csv")}
        seen = set()
        for row in rows(archive, "test_labels.csv"):
            key = row["id"]
            if key not in test_ids or key in seen:
                raise ValueError("Invalid Jigsaw test label identifier")
            seen.add(key)
            if any(row.get(k) not in {"0", "1"} for k in LABELS):
                invalid += 1
            else:
                test += 1
                positive_test.update({name: int(row[name]) for name in LABELS})
    return {"train": train, "scored_test": test, "excluded_test": invalid + len(test_ids - seen),
            "labels": LABELS, "positive_counts": {"train": dict(positive_train), "test": dict(positive_test)},
            "context": "The export contains single comments with no conversation or reply IDs."}


def acquire(offline=False, jigsaw=False, report_path=MANIFEST):
    previous = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    revision = "01d742279dac941981f53806154481c0e15ee686"
    hatecheck_rev = "3490854f969111a32c55c05f0d9788b471337fa9"
    hatecheck_base = f"https://raw.githubusercontent.com/paul-rottger/hatecheck-data/{hatecheck_rev}"
    specs = {
        "hatecheck": ("CC-BY-4.0", hatecheck_rev, {name: f"{hatecheck_base}/{name}"
                                                   for name in ("test_suite_cases.csv", "LICENSE")}),
        "cad": ("CC-BY-4.0", "ConvoKit contextual-abuse v0", {"contextual-abuse.zip": CAD}),
        "hatexplain": ("Repository license applies to code. Separate data redistribution terms unverified.",
                         revision, {"dataset.json": f"{HX}/{revision}/Data/dataset.json",
                                    "post_id_divisions.json": f"{HX}/{revision}/Data/post_id_divisions.json"}),
        "conversational_hate": ("No separate data license verified. Local research copy only.",
                                 QIAN.rsplit("/", 1)[-1], {"source.zip": QIAN}),
        "jigsaw": ("Kaggle competition terms", "Official competition export",
                   {"jigsaw-toxic-comment-classification-challenge.zip":
                    "https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data"}),
    }
    jigsaw_error = None
    if jigsaw and not offline:
        path = RAW / "jigsaw/jigsaw-toxic-comment-classification-challenge.zip"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(["kaggle", "competitions", "download", "-c", "jigsaw-toxic-comment-classification-challenge",
                                "-p", str(path.parent)], check=True)
            except (OSError, subprocess.CalledProcessError):
                jigsaw_error = "Official download failed. Check CLI installation, credentials and competition enrollment."
    inventory = {}
    for key, (license_name, version, urls) in specs.items():
        entry = inventory[key] = {"license": license_name, "version": version, "sources": urls, "files": {}}
        missing = []
        for name, url in urls.items():
            path = RAW / key / name
            try:
                if key != "jigsaw":
                    download(url, path, offline)
                if not path.is_file():
                    raise FileNotFoundError(name)
                checksum = digest(path)
                known = previous.get(key, {}).get("files", {}).get(name, {}).get("sha256")
                if known and known != checksum:
                    raise ValueError(f"Raw checksum mismatch for {key}/{name}")
                entry["files"][name] = {"sha256": checksum, "bytes": path.stat().st_size}
            except (OSError, requests.RequestException):
                missing.append(name)
        entry["missing"] = missing
        entry["status"] = "incomplete" if missing else "available"
    if inventory["hatecheck"]["status"] == "available":
        with (RAW / "hatecheck/test_suite_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
            cases = list(csv.DictReader(stream))
        if len({r["case_id"] for r in cases}) != len(cases) or any(
            r["label_gold"] not in {"hateful", "non-hateful"} or not r["test_case"] for r in cases
        ):
            raise ValueError("Invalid HateCheck cases")
        inventory["hatecheck"]["statistics"] = {
            "labels": dict(Counter(r["label_gold"] for r in cases)),
            "functionalities": len({r["functionality"] for r in cases}),
        }
    if inventory["cad"]["files"]:
        from src.data.cad import load_cad
        _, inventory["cad"]["statistics"] = load_cad()
    if "dataset.json" in inventory["hatexplain"]["files"]:
        inventory["hatexplain"]["statistics"] = inspect_hx(RAW / "hatexplain/dataset.json", RAW / "hatexplain/post_id_divisions.json")
    if inventory["conversational_hate"]["files"]:
        inventory["conversational_hate"]["statistics"] = inspect_qian(RAW / "conversational_hate/source.zip")
    if inventory["jigsaw"]["files"]:
        inventory["jigsaw"]["statistics"] = inspect_jigsaw(RAW / "jigsaw/jigsaw-toxic-comment-classification-challenge.zip")
    else:
        if jigsaw_error:
            inventory["jigsaw"]["acquisition_error"] = jigsaw_error
        inventory["jigsaw"]["next_action"] = "Accept the competition rules in Kaggle, configure the official Kaggle CLI, and run with --jigsaw."
    write_json(report_path, inventory)
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acquire and validate research data")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jigsaw", action="store_true")
    args = parser.parse_args()
    print({key: row["status"] for key, row in acquire(args.offline, args.jigsaw).items()})
