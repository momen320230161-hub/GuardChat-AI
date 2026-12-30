import re


def spans(text, limit=32):
    return [(match.start(), match.end(), match.group()) for match in list(re.finditer(r"\S+", text))[:limit]]


def explain(text, evaluate, base, limit=32):
    tokens = spans(text, limit)
    if not tokens:
        return []
    variants = [text[:start] + "[MASK]" + text[end:] for start, end, _ in tokens]
    return [{"start": start, "end": end, "token": token, "delta": float(base - score)}
            for (start, end, token), score in zip(tokens, evaluate(variants))]


def cad_rationale_alignment(rationale, explanation):
    # CAD highlights are strings. Require a single exact token-sequence match.
    words = rationale.casefold().split()
    observed = [piece["token"].casefold() for piece in explanation]
    matches = [i for i in range(len(observed) - len(words) + 1) if observed[i:i + len(words)] == words]
    if len(matches) != 1:
        return None
    gold = set(range(matches[0], matches[0] + len(words)))
    predicted = set(sorted(range(len(observed)), key=lambda i: explanation[i]["delta"], reverse=True)[:len(words)])
    return len(gold & predicted) / len(gold)
