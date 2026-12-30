from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Pt
from reportlab.lib import colors
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from build_paper import CORE, ROOT, evidence, load

W, H = 960, 540
PAPER, INK, MOSS, RUST, LIGHT, GRAY, RULE, WHITE = (
    "F5F5EC", "20352C", "355D4F", "A95230", "E5ECDF", "506157", "CED8CC", "FFFFFF"
)
GROUPS = ["Research framing", "Dataset & protocol", "Transformer models", "Conversation graphs",
          "Results & explanations", "Application & outlook"]


class Deck:
    def __init__(self, directory):
        self.ppt = Presentation()
        self.ppt.slide_width = Pt(W)
        self.ppt.slide_height = Pt(H)
        self.output = directory
        self.pdf = canvas.Canvas(str(directory / "GuardChat_Presentation.pdf"), pagesize=(W, H))
        self.pdf.setTitle("GuardChat AI | Academic project presentation")

    def shade(self, color):
        return colors.HexColor("#" + color)

    def rect(self, x, y, width, height, color):
        shape = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(width), Pt(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(color)
        shape.line.fill.background()
        self.pdf.setFillColor(self.shade(color))
        self.pdf.rect(x, H - y - height, width, height, stroke=0, fill=1)

    def text(self, x, y, width, value, size=19, color=INK, bold=False):
        font = "Helvetica-Bold" if bold else "Helvetica"
        lines = []
        for paragraph in value.split("\n"):
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}".strip()
                if line and stringWidth(candidate, font, size) > width - 12:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        leading = size * 1.23
        height = leading * len(lines) + 5
        if x + width > W or y + height > H:
            raise ValueError(f"Text box extends past slide {len(self.ppt.slides)}: {value}")
        self.pdf.setFillColor(self.shade(color))
        self.pdf.setFont(font, size)
        for index, line in enumerate(lines):
            self.pdf.drawString(x, H - y - size - index * leading, line)
        box = self.slide.shapes.add_textbox(Pt(x), Pt(y), Pt(width), Pt(height))
        frame = box.text_frame
        frame.clear()
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        frame.vertical_anchor = MSO_ANCHOR.TOP
        frame.word_wrap = False
        for index, line in enumerate(lines):
            para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            para.text = line
            para.font.name = "Arial"
            para.font.size = Pt(size)
            para.font.bold = bold
            para.font.color.rgb = RGBColor.from_string(color)
            para.space_before = para.space_after = Pt(0)
            para.line_spacing = Pt(leading)
        return height

    def arrow(self, x, y, width, color=MOSS):
        self.rect(x, y + 5, width - 8, 2, color)
        tip = self.slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Pt(x + width - 10), Pt(y), Pt(11), Pt(12))
        tip.rotation = 90
        tip.fill.solid()
        tip.fill.fore_color.rgb = RGBColor.from_string(color)
        tip.line.fill.background()
        self.pdf.setFillColor(self.shade(color))
        path = self.pdf.beginPath()
        path.moveTo(x + width, H - y - 6)
        path.lineTo(x + width - 10, H - y)
        path.lineTo(x + width - 10, H - y - 12)
        path.close()
        self.pdf.drawPath(path, fill=1, stroke=0)

    def page(self, group, title, subtitle=None, notes="", refs=()):
        if len(self.ppt.slides):
            self.pdf.showPage()
        self.slide = self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        index = len(self.ppt.slides)
        self.rect(0, 0, W, H, PAPER)
        if index > 1:
            self.text(52, 38, 855, group, 12, MOSS, True)
            height = self.text(52, 62, 865, title, 34, INK, True)
            if height > 49:
                raise ValueError(f"Slide title wraps at slide {index}: {title}")
            if subtitle:
                self.text(52, 115, 855, subtitle, 15, GRAY)
            self.rect(52, 486, 856, 1, RULE)
            self.text(52, 502, 680, "GuardChat AI  /  University research project", 10, GRAY)
            self.text(881, 502, 28, str(index), 10, GRAY)
        self.slide.notes_slide.notes_text_frame.text = notes + ("\n\n" + "\n".join(refs) if refs else "")

    def cards(self, pairs, y=174):
        width = 266
        for index, (title, text) in enumerate(pairs):
            x = 52 + index * 294
            self.rect(x, y, width, 235, LIGHT if index != 1 else "ECE6D7")
            label_height = self.text(x + 18, y + 17, width - 36, title, 22, MOSS, True)
            body = self.text(x + 18, y + 27 + label_height, width - 36, text, 18)
            if label_height + body > 190:
                raise ValueError(f"Card overflow at slide {len(self.ppt.slides)}")

    def stack(self, pairs, y=164):
        for title, text in pairs:
            head = self.text(66, y, 228, title, 16, MOSS, True)
            body = self.text(298, y, 598, text, 17)
            y += max(head, body) + 14
            self.rect(66, y - 6, 828, 1, RULE)
        if y > 485:
            raise ValueError(f"Stack overflow at slide {len(self.ppt.slides)}")

    def flow(self, labels):
        gap = 24
        width = (856 - gap * (len(labels) - 1)) / len(labels)
        for index, (title, note) in enumerate(labels):
            x = 52 + index * (width + gap)
            self.rect(x, 200, width, 166, LIGHT)
            height = self.text(x + 12, 222, width - 24, title, 18, MOSS, True)
            self.text(x + 12, 231 + height, width - 24, note, 14)
            if index < len(labels) - 1:
                self.arrow(x + width + 3, 270, gap - 5)

    def chart(self, report, models=CORE):
        vals = [(name, report["models"][key]) for key, name in models.items()]
        left = 339
        span = 496
        for index, (label, result) in enumerate(vals):
            y = 167 + index * 57
            self.text(53, y + 2, 278, label, 16, INK, True)
            for offset, field, fill in [(0, "f1_macro", MOSS), (18, "pr_auc_average_precision", RUST)]:
                value = result[field]
                self.rect(left, y + offset, span, 10, LIGHT)
                self.rect(left, y + offset, span * value, 10, fill)
                self.text(left + span + 10, y + offset - 4, 75, f"{value:.3f}", 10, INK, True)
        self.rect(343, 456, 16, 8, MOSS)
        self.text(367, 450, 141, "Macro F1", 12, GRAY)
        self.rect(509, 456, 16, 8, RUST)
        self.text(533, 450, 245, "Average precision (AP)", 12, GRAY)

    def finish(self):
        self.ppt.save(self.output / "GuardChat_Presentation.pptx")
        self.pdf.showPage()
        self.pdf.save()


def build():
    output = ROOT / "presentation"
    output.mkdir(exist_ok=True)
    report, reports = evidence()
    run = f"{report['profile']}-{report['seed']}"
    count = sum(report["target_counts"]["test"].values())
    metrics = report["models"]
    audit = load("datasets/manifests/cad-v2/audit.json")
    refs = load("research/references/sources.json")
    urls = [ref["url"] for ref in refs]
    deck = Deck(output)
    deck.page("", "", notes="Egypt-Japan University of Science and Technology. Data Security course project.")
    deck.rect(0, 0, W, 13, MOSS)
    deck.text(54, 116, 830, "GuardChat AI", 63, INK, True)
    deck.text(56, 213, 810, "Context-aware hate speech detection", 30, MOSS, True)
    deck.text(56, 284, 720, "A matched comparison of transformer and graph neural network models", 23)
    deck.text(56, 449, 700, "Egypt-Japan University of Science and Technology", 16, GRAY)

    deck.page("Research question", "Does conversation structure improve detection?",
              "The benchmark labels identity-directed abuse in English Reddit messages", refs=(urls[0], urls[4]))
    deck.cards([("Text alone", "Compare logistic regression and DistilBERT on the target turn."),
                ("Past context", "Use one bounded prefix for the sequential and graph methods."),
                ("Graph structure", "Compare observed edges against an edge-free control.")])

    deck.page("Dataset", "One frozen CAD benchmark",
              "Every core model is scored on the same IDs and binary labels", refs=(urls[0], urls[7]))
    deck.stack([("Source", f"{audit['raw_rows']:,} annotated utterances from ConvoKit CAD."),
                ("Eligibility", "Identity-directed abuse is positive. Other verified CAD primary categories are negative."),
                ("Partitioning", "Official conversation splits. Remove duplicate copies by test, validation and training priority."),
                ("Reproducibility", "Publish record IDs, labels, context edges, exclusions and SHA-256 digests.")])

    deck.page("Architecture", "Five paths from evidence to prediction",
              "The text-only checkpoint supplies the GNNs' frozen message encoder", refs=tuple(urls[1:4]))
    deck.flow([("CAD inputs", "Target message and permitted prior turns"),
               ("Text models", "Word and character TF-IDF or DistilBERT"),
               ("Graph models", "Mean-pooled embeddings and typed causal edges"),
               ("Scoring", "Validation threshold and held-out predictions")])

    deck.page("Conversation graphs", "Earlier messages supply the context",
              "Observed ancestors are kept before the recent-message fill")
    deck.stack([("Bounded prefix", "At most eight earlier messages and the target. Timestamp ties provide no causal edge."),
                ("Relation types", "Chronological neighbor, observed reply and prior turn by the same known speaker."),
                ("Graph coverage", f"{audit['graph']['test']['isolated_targets']:,} eligible test targets have no incoming edge."),
                ("Leakage checks", "Every edge stays in one thread and split and flows strictly forward in time.")])

    deck.page("Results", "Held-out CAD model comparison",
              f"{run}, {count:,} shared held-out targets",
              notes=f"Source: results/metrics/{run}.json. All model thresholds come from CAD validation.")
    deck.chart(report)

    deck.page("Results", "Context and edge ablations",
              "Macro F1 is compared on matched held-out records")
    paired = load(f"results/ablations/{run}_paired.json", {}).get("comparisons", {})
    comparison = [
        ("Sequential minus text", "sequence_minus_text"),
        ("GraphSAGE minus sequence", "sage_minus_sequence"),
        ("R-GCN minus sequence", "rgcn_minus_sequence"),
        ("GraphSAGE minus self-only", "sage_minus_sage_self"),
    ]
    rows = []
    for label, key in comparison:
        if key in paired:
            estimate = paired[key]
            low, high = estimate["interval_95"]
            rows.append((label, f"Macro F1 change {estimate['macro_f1_delta']:+.3f}. Paired 95% interval {low:+.3f} to {high:+.3f}."))
    if rows:
        deck.stack(rows)
    else:
        deck.stack([("Matched comparison", f"Sequential macro F1 {metrics['sequence']['f1_macro']:.3f}. "
                                           f"GraphSAGE macro F1 {metrics['sage']['f1_macro']:.3f}.")])

    modern = load("results/metrics/full-modern-42.json")
    if modern and {"tfidf", "modern_text", "modern_sequence", "modern_sage",
                   "modern_rgcn", "modern_gat"} <= modern["models"].keys():
        modern_models = {
            "tfidf": "TF-IDF",
            "modern_text": "ModernBERT text",
            "modern_sequence": "ModernBERT sequence",
            "modern_sage": "ModernBERT + GraphSAGE",
            "modern_rgcn": "ModernBERT + R-GCN",
            "modern_gat": "ModernBERT + GAT",
        }
        deck.page("ModernBERT extension", "Full frozen CAD test set",
                  "A separate encoder family; all models share the same 5,221 targets",
                  notes="Source: results/metrics/full-modern-42.json. Checkpoints and thresholds selected on validation.")
        deck.chart(modern, modern_models)
        modern_paired = load("results/ablations/full-modern-42_paired.json", {}).get("comparisons", {})
        modern_rows = []
        for label, key in (
            ("GAT minus text-only ModernBERT", "modern_gat_minus_modern_text"),
            ("GAT minus edge-free GAT", "modern_gat_minus_modern_gat_self"),
            ("GAT minus reply-only GAT", "modern_gat_minus_modern_gat_reply"),
        ):
            if key in modern_paired:
                result = modern_paired[key]
                low, high = result["interval_95"]
                modern_rows.append((label, f"{result['macro_f1_delta']:+.3f}; "
                                            f"paired 95% interval {low:+.3f} to {high:+.3f}."))
        deck.page("ModernBERT extension", "GAT and edge controls",
                  "Paired bootstrap resamples conversations, conditional on selected checkpoints and thresholds")
        if modern_rows:
            deck.stack(modern_rows)
            deck.stack([("Interpretation", "All intervals include zero; the experiment does not show a clear "
                                          "benefit from graph message passing.")], y=390)
        else:
            deck.stack([("Paired comparison", "Full-run GAT controls are not available.")])

    deck.page("Robustness", "Functional tests and interpretation",
              "HateCheck and HateXplain use independent evaluation protocols", refs=(urls[5], urls[6]))
    check = load(f"results/metrics/hatecheck-{run}-text.json") or load("results/metrics/hatecheck-smoke-42-text.json")
    hx = load("results/metrics/hatexplain.json")
    cards = [("CAD errors", "Slice counter speech, non-hateful slurs, quotations and context requirements."),
             ("HateCheck", (f"{check['overall']['accuracy']:.1%} of {check['overall']['n']:,} cases passed with the "
                            f"{check['run']} text model and its fixed CAD threshold.") if check else
                           "The standalone test uses functional cases at the frozen CAD threshold."),
             ("HateXplain", (f"The separate three-class model scored {hx['test_report']['macro avg']['f1-score']:.3f} "
                             f"macro F1. Mean rationale overlap was {hx['rationale_alignment']['mean_overlap']:.3f}.")
                            if hx else "The separate evaluation compares token occlusion with aligned human rationales.")]
    deck.cards(cards)

    deck.page("Application", "Local moderation and human review",
              "The reviewer can inspect message scores, context and attribution")
    deck.flow([("Chat", "Two participants, explicit replies and a causal message prefix"),
               ("Model", "Verified artifact, model score and decision threshold"),
               ("Evidence", "Token masking, relation ablation and graph visualization"),
               ("Review", "Confirm, dismiss or record a false positive. Clear the session locally.")])

    deck.page("Limitations", "Evidence and remaining scope",
              "English Reddit annotations and missing reply metadata constrain generalization")
    latest_full = next((item for item in reports if item["profile"] == "full"), None)
    full_models = len(CORE.keys() & latest_full["models"].keys()) if latest_full else 0
    deck.stack([("Full benchmark", f"{full_models} of 5 full-profile models exported for seed 42."),
                ("Scope", "The Civil Comments threat classifier is an independent experimental output."),
                ("Access", "Jigsaw depends on authorized competition access and a configured Kaggle CLI."),
                ("Independent comparison", "Exchange the verified CAD manifest and compare submitted predictions on identical target labels.")])
    deck.finish()


if __name__ == "__main__":
    build()
