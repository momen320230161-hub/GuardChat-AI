import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.catalog import MODEL_NAMES
from src.security.integrity import ROOT


def export_figures(report):
    family_suffix = "-modern" if report.get("family") == "modernbert" else ""
    label = f"{report['profile']}{family_suffix}-{report['seed']}"
    directory = ROOT / "results/figures"
    directory.mkdir(parents=True, exist_ok=True)
    core = [(name, report["models"][name]) for name in MODEL_NAMES if name in report["models"]]
    if not core:
        return []
    fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    rows = np.arange(len(core))
    ax.barh(rows - 0.17, [v["f1_macro"] for _, v in core], height=0.3, color="#34594c", label="Macro F1")
    ax.barh(rows + 0.17, [v["pr_auc_average_precision"] for _, v in core], height=0.3,
            color="#b76743", label="Average precision")
    ax.set_yticks(rows, [MODEL_NAMES[name] for name, _ in core])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    family_label = "ModernBERT" if report.get("family") == "modernbert" else "DistilBERT"
    ax.set_title(f"CAD held-out · {family_label} · {report['profile']} · seed {report['seed']}", fontsize=12)
    ax.set_xlabel("Score")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    output = directory / f"{label}_comparison.png"
    fig.savefig(output, dpi=185, facecolor="#fcfcf9")
    plt.close(fig)
    return [output]


if __name__ == "__main__":
    for path in sorted((ROOT / "results/metrics").glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if "profile" in report and "seed" in report:
            export_figures(report)
