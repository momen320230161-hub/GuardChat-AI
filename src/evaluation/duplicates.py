"""Audit cross-split word-trigram Jaccard overlap without changing eligibility."""
from collections import Counter, defaultdict
from math import ceil
import re

from src.data.cad import load_cad
from src.security.integrity import ROOT, write_json


def near_duplicate_audit(messages, threshold=0.85):
    if not 0 < threshold <= 1:
        raise ValueError("The threshold must be greater than zero and at most one")
    groups = []
    for message in messages:
        words = re.findall(r"\w+", message.text.casefold())
        groups.append(set(zip(words, words[1:], words[2:])) if len(words) >= 7 else set())

    frequencies = Counter(shingle for shingles in groups for shingle in shingles)
    index = defaultdict(list)
    hits = Counter()
    pairs = []
    candidates = 0
    for i, shingles in enumerate(groups):
        if not shingles:
            continue
        # With a shared token order, any matching pair must share a prefix
        # token. Otherwise one side has too few remaining tokens to match.
        prefix_size = len(shingles) - ceil(len(shingles) * threshold - 1e-12) + 1
        signatures = sorted(shingles, key=lambda shingle: (frequencies[shingle], shingle))[:prefix_size]
        previous = {j for signature in signatures for j in index[signature]}
        for j in sorted(previous):
            if messages[i].split == messages[j].split:
                continue
            if min(len(shingles), len(groups[j])) < threshold * max(len(shingles), len(groups[j])):
                continue
            candidates += 1
            similarity = len(shingles & groups[j]) / len(shingles | groups[j])
            if similarity >= threshold:
                split_pair = "/".join(sorted((messages[i].split, messages[j].split)))
                hits[split_pair] += 1
                pairs.append({"first": messages[j].id, "second": messages[i].id, "splits": split_pair,
                              "jaccard": similarity})
        for signature in signatures:
            index[signature].append(i)
    return {"method": "Prefix-filtered exact Jaccard on word trigrams", "threshold": threshold,
            "messages": len(messages), "covered_messages": sum(bool(shingles) for shingles in groups),
            "candidate_pairs": candidates, "near_pairs": dict(hits), "pairs": pairs,
            "limitations": "Excludes messages shorter than seven words and semantic duplicates with low lexical overlap."}


if __name__ == "__main__":
    messages, _ = load_cad()
    report = near_duplicate_audit(messages)
    write_json(ROOT / "results/audit/near_duplicates.json", report)
    print({key: value for key, value in report.items() if key != "pairs"})
