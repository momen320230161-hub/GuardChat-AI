from collections import Counter, defaultdict
from dataclasses import dataclass
import random

from src.data.acquire import RAW, archive_rows
from src.security.integrity import clean, redact

PRIMARY = {"Neutral", "IdentityDirectedAbuse", "AffiliationDirectedAbuse",
           "PersonDirectedAbuse", "CounterSpeech", "Slur"}
SPLITS = ("train", "dev", "test")
PLACEHOLDERS = {"", "[deleted]", "[removed]", "nan", "none", "na", "n/a"}


@dataclass(frozen=True)
class Message:
    id: str
    thread: str
    text: str
    speaker: str | None
    timestamp: int
    parent: str | None = None
    split: str | None = None
    label: int | None = None
    category: str | None = None
    context: str | None = None
    target_group: str | None = None
    rationale: str | None = None
    annotation_id: str | None = None


def load_cad(path=RAW / "cad/contextual-abuse.zip", *, include_exclusions=False):
    rows = list(archive_rows(path, "utterances.jsonl"))
    ids = {row["id"]: row for row in rows}
    if len(ids) != len(rows):
        raise ValueError("CAD utterance identifiers must be unique")
    groups = defaultdict(set)
    text_splits = defaultdict(set)
    keys = Counter()
    threat = Counter()
    missing_parent = 0
    unknown_speaker = 0
    missing_timestamp = 0
    equal_time_parent = 0
    for row in rows:
        meta = row["meta"]
        split = meta["split"]
        if not isinstance(row["text"], str) or type(row["timestamp"]) is not int:
            raise ValueError("Unexpected CAD text or timestamp representation")
        missing_timestamp += row["timestamp"] <= 0
        if not all(isinstance(row[key], str) and row[key] for key in ("id", "conversation_id")):
            raise ValueError("Invalid CAD utterance or thread ID")
        parent = row["reply-to"]
        missing_parent += bool(parent) and parent not in ids
        equal_time_parent += parent in ids and ids[parent]["timestamp"] == row["timestamp"]
        unknown_speaker += str(row["speaker"] or "").casefold() in PLACEHOLDERS
        keys.update(meta.keys())
        if "threatening language" in str(meta.get("annotation_Secondary", "")).casefold():
            threat[split] += 1
        if split in SPLITS:
            groups[row["conversation_id"]].add(split)
            text_splits[redact(row["text"]).casefold()].add(split)
        elif not split.startswith("exclude_"):
            raise ValueError("Unexpected CAD split")
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Conversation crosses official splits")
    duplicates = {text for text, splits in text_splits.items() if len(splits) > 1}
    messages = []
    exclusions = {}
    removed = Counter()
    seen = {}
    speakers = defaultdict(dict)
    priority = {"test": 0, "dev": 1, "train": 2}
    for row in sorted(rows, key=lambda row: (priority.get(row["meta"]["split"], 3), row["id"])):
        meta = row["meta"]
        split = meta["split"]
        text = redact(row["text"])
        key = text.casefold()
        category = meta.get("annotation_Primary")
        labels = [category] if isinstance(category, str) else category
        if split not in SPLITS:
            reason = split
        elif key in PLACEHOLDERS:
            reason = "unusable_text"
        elif not isinstance(labels, list) or not labels or any(
            not isinstance(label, str) or label not in PRIMARY for label in labels
        ):
            reason = "missing_or_unknown_primary"
        elif key in seen:
            reason = "duplicate_within_split" if seen[key].split == split else "duplicate_cross_split"
        else:
            reason = None
        if reason:
            exclusions[row["id"]] = {"split": split, "reason": reason}
            removed[split] += 1
            continue
        thread = row["conversation_id"]
        author = str(row["speaker"] or "")
        local = speakers[thread]
        speaker = str(local.setdefault(author, len(local) + 1)) if author.casefold() not in PLACEHOLDERS else None
        highlight = meta.get("annotation_highlighted")
        message = Message(
            id=row["id"], thread=thread, text=text, speaker=speaker,
            timestamp=row["timestamp"], parent=row["reply-to"],
            split=split, label=int("IdentityDirectedAbuse" in labels), category="|".join(labels),
            context=meta.get("annotation_Context"), target_group=meta.get("annotation_Target_top.level.category"),
            rationale=redact(highlight) if isinstance(highlight, str) and clean(highlight).casefold() not in
            PLACEHOLDERS else None, annotation_id=meta.get("id"),
        )
        seen[key] = message
        messages.append(message)
    counts = {split: dict(Counter(m.category for m in messages if m.split == split)) for split in SPLITS}
    return messages, {
        "raw_rows": len(rows), "official_rows": dict(Counter(r["meta"]["split"] for r in rows)),
        "fields": sorted(rows[0]), "metadata_presence": dict(keys), "eligible_categories": counts,
        "eligible_threads": len({m.thread for m in messages}), "cross_split_threads": 0,
        "duplicate_text_keys_removed": len(duplicates), "removed_by_split": dict(removed),
        "absent_parent_references": missing_parent, "equal_timestamp_parent_references": equal_time_parent,
        **({"exclusions": exclusions} if include_exclusions else {}),
        "nonpositive_timestamps": missing_timestamp, "missing_speaker_rows": unknown_speaker, "explicit_threatening_annotations_by_split": dict(threat),
    }


def select_targets(messages, limits, seed=42):
    # Target membership is held fixed across model seeds.
    rng = random.Random(seed)
    result = {}
    for split in SPLITS:
        pool = [m for m in messages if m.split == split]
        rng.shuffle(pool)
        cap = limits.get(split, len(pool))
        if cap < len(pool):
            positive = [m for m in pool if m.label == 1]
            negative = [m for m in pool if m.label == 0]
            count = max(1, round(cap * len(positive) / len(pool)))
            pool = positive[:count] + negative[:cap - count]
            rng.shuffle(pool)
        if {m.label for m in pool} != {0, 1}:
            raise ValueError(f"Both labels are required for {split}")
        result[split] = pool
    return result
