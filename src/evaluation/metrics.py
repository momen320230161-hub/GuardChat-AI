from collections import defaultdict
from time import perf_counter

import numpy as np
from sklearn import metrics


def threshold_for(y, scores):
    y = np.asarray(y)
    scores = np.asarray(scores)
    def rank(threshold):
        predicted = scores >= threshold
        return (metrics.f1_score(y, predicted, average="macro"),
                metrics.recall_score(y, predicted, zero_division=0), -abs(threshold - 0.5))
    return max((step / 20 for step in range(1, 20)), key=rank)


def summarize(y, scores, threshold):
    y = np.asarray(y)
    scores = np.asarray(scores)
    predicted = scores >= threshold
    tn, fp, fn, tp = map(int, metrics.confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    valid = len(np.unique(y)) == 2
    safe_rate = lambda n, d: n / d if d else None
    return {
        "n": len(y), "positive_support": tp + fn, "threshold": threshold,
        "accuracy": metrics.accuracy_score(y, predicted),
        "balanced_accuracy": ((tn / (tn + fp) + tp / (tp + fn)) / 2) if valid else None,
        **{f"f1_{average}": metrics.f1_score(y, predicted, average=average, labels=[0, 1], zero_division=0)
           for average in ("macro", "micro", "weighted")},
        "precision": metrics.precision_score(y, predicted, zero_division=0),
        "recall": metrics.recall_score(y, predicted, zero_division=0),
        "precision_per_class": metrics.precision_score(y, predicted, labels=[0, 1], average=None, zero_division=0).tolist(),
        "recall_per_class": metrics.recall_score(y, predicted, labels=[0, 1], average=None, zero_division=0).tolist(),
        "f1_per_class": metrics.f1_score(y, predicted, average=None, labels=[0, 1], zero_division=0).tolist(),
        "roc_auc": metrics.roc_auc_score(y, scores) if valid else None,
        "pr_auc_average_precision": metrics.average_precision_score(y, scores) if valid else None,
        "confusion": [[tn, fp], [fn, tp]], "false_positive_rate": safe_rate(fp, tn + fp),
        "false_negative_rate": safe_rate(fn, tp + fn),
    }


def group_interval(targets, scores, threshold, seed, samples=250):
    by_thread = defaultdict(list)
    for index, row in enumerate(targets):
        by_thread[row.thread].append(index)
    groups = list(by_thread.values())
    rng = np.random.default_rng(seed)
    y = np.asarray([x.label for x in targets])
    prediction = scores >= threshold
    values = []
    for _ in range(samples):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[indices])) == 2:
            values.append(metrics.f1_score(y[indices], prediction[indices], average="macro"))
    return [float(x) for x in np.quantile(values, [0.025, 0.975])] if values else None


def slices(targets, scores, threshold):
    results = {}
    groups = {
        **{f"primary/{name}": [i for i, m in enumerate(targets) if m.category == name]
           for name in sorted({m.category for m in targets})},
        **{f"annotation_context/{name}": [i for i, m in enumerate(targets) if m.context == name]
           for name in ("CurrentContent", "PreviousContent")},
        **{f"annotated_target/{group}": [i for i, m in enumerate(targets) if m.target_group == group]
           for group in sorted({m.target_group for m in targets if m.target_group})},
        "quotation_punctuation_proxy": [i for i, m in enumerate(targets) if '"' in m.text or "“" in m.text or m.text.startswith(">")],
    }
    for name, indices in groups.items():
        if not indices:
            continue
        y = [targets[i].label for i in indices]
        summary = summarize(y, scores[indices], threshold)
        results[name] = {key: summary[key] for key in ("n", "positive_support", "false_positive_rate", "false_negative_rate")}
    return results
