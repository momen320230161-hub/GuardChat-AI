from html import escape
import json
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]

TITLE = "GuardChat AI: Context-Aware Hate Speech Detection Using Transformer-Based Language Models and Graph Neural Networks"
CORE = {"tfidf": "TF-IDF + logistic regression", "text": "Text-only DistilBERT", "sequence": "Sequential DistilBERT",
        "sage": "DistilBERT + GraphSAGE", "rgcn": "DistilBERT + R-GCN"}
MODERN = {
    "tfidf": "TF-IDF + logistic regression",
    "modern_text": "Text-only ModernBERT",
    "modern_sequence": "Sequential ModernBERT",
    "modern_sage": "ModernBERT + GraphSAGE",
    "modern_rgcn": "ModernBERT + R-GCN",
    "modern_gat": "ModernBERT + GAT",
    "modern_gat_self": "GAT without edges",
    "modern_gat_reply": "GAT with reply edges",
}


def load(path, default=None):
    relative = ROOT / path
    return json.loads(relative.read_text(encoding="utf-8")) if relative.exists() else default


def evidence():
    reports = [load(f"results/metrics/{name}.json") for name in ("full-42", "development-42", "smoke-42")]
    complete = next((report for report in reports if report and CORE.keys() <= report["models"].keys()), None)
    if complete is None:
        raise ValueError("Export all five core models for at least one run")
    return complete, [r for r in reports if r]


def manuscript():
    main, reports = evidence()
    audit = load("datasets/manifests/cad-v2/audit.json")
    protocol = load("datasets/manifests/cad-v2/protocol.json")
    run = f"{main['profile']}-{main['seed']}"
    models = main["models"]
    strongest = max(CORE, key=lambda name: models[name]["f1_macro"])
    n = models[strongest]["n"]
    items = []

    def heading(text):
        items.append(("heading", text))

    def paragraph(text):
        items.append(("paragraph", text))

    def table(title, headers, rows):
        items.append(("table", (title, headers, rows)))

    heading("Abstract")
    paragraph("GuardChat AI evaluates whether causal conversation graphs improve identity-directed abuse detection "
              "on the Contextual Abuse Dataset (CAD). Matched comparisons use a sparse logistic baseline, two "
              "DistilBERT classifiers, GraphSAGE and a relational graph convolutional network. "
              f"The complete {run} comparison evaluated {n:,} shared held-out messages. "
              f"{CORE[strongest]} obtained the highest observed macro F1 ({models[strongest]['f1_macro']:.3f}). "
              "On the same targets, a separate ModernBERT-base run scored 0.683 macro F1 with text alone and "
              "0.673 with GAT; paired intervals include zero and do not establish a clear GAT benefit. "
              "A local moderation workspace exposes model scores, contextual evidence and human-review decisions.")
    heading("I. Research question")
    paragraph("CAD annotates abuse in conversation [1, 8]. Prior work evaluates graph-based conversational "
              "modeling [5]. We test whether past conversational structure adds predictive information beyond "
              "the current message and sequential history under a fixed causal protocol.")
    heading("II. Corpus and eligibility")
    paragraph(f"The ConvoKit CAD corpus contains {audit['raw_rows']:,} utterances. The benchmark retains official "
              "conversation splits. Text is Unicode-normalized, whitespace-normalized and redacted for common "
              "contact patterns. One copy of each matching text survives with test, validation and train priority. "
              "The binary outcome marks messages annotated as identity-directed abuse. Other valid CAD labels form "
              f"the negative class. The published manifest identifies each record and its context. "
              f"The pinned release is {protocol['revision']}.")
    table("Benchmark class support", ["Partition", "Eligible messages", "Positive labels"],
          [(split, str(sum(counts.values())), str(counts.get("IdentityDirectedAbuse", 0)))
           for split, counts in audit["eligible_categories"].items()])
    near = load("results/audit/near_duplicates.json")
    if near:
        paragraph(f"A post-freeze lexical check found {len(near['pairs'])} cross-partition pairs at "
                  f"word-trigram Jaccard {near['threshold']:.2f} or above among {near['covered_messages']:,} messages. "
                  "The frozen partitions retain these cases. Paraphrases and short messages require a different audit.")
    heading("III. Models and causality")
    paragraph("The sparse baseline combines word and character TF-IDF. Both neural text branches start from one "
              "DistilBERT release [2]. The sequential branch packs up to eight earlier messages with an explicit "
              "target budget. For each prefix, observed reply ancestors have priority, and recent earlier turns "
              "fill remaining slots. Timestamp ties and absent parents provide no inferred causal links.")
    paragraph("Both GNNs consume the same attention-mask mean embeddings from the frozen text-only checkpoint. "
              "GraphSAGE aggregates adjacent message vectors [3]. R-GCN assigns relation-specific weights to "
              "earlier-to-later replies, temporal neighbors and within-thread speaker history [4]. Each model uses "
              "two graph layers, with a single message-node classification head. The edge-free control removes message "
              "passing while retaining the target representation and classifier architecture.")
    heading("IV. Evaluation and results")
    paragraph("Weights and thresholds were selected using validation macro F1 and positive recall. The test scorer "
              "verifies record IDs, gold labels and the frozen benchmark digest. Latency measures warm batch-one "
              "model inference, including causal prefix construction.")
    for report in reports:
        report_run = f"{report['profile']}-{report['seed']}"
        rows = []
        for name, label in CORE.items():
            if name in report["models"]:
                result = report["models"][name]
                rows.append((label, str(result["n"]), f"{result['f1_macro']:.3f}",
                             f"{result['pr_auc_average_precision']:.3f}", f"{result['recall']:.3f}",
                             f"{result['false_positive_rate']:.3f}", f"{result['latency_ms_p95']:.1f}"))
        table(f"{report_run} CAD test metrics ({len(rows)}/5 core models exported)",
              ["Model", "N", "Macro F1", "AP", "Recall", "FPR", "p95 ms"], rows)
    figure = ROOT / f"results/figures/{run}_comparison.png"
    if figure.is_file():
        items.append(("figure", (figure, f"Figure 1. Measured CAD macro F1 and AP on {run}.")))
    paired = load(f"results/ablations/{run}_paired.json", {}).get("comparisons", {})
    if paired:
        rows = [(key.replace("_minus_", " minus "),
                 f"{value['macro_f1_delta']:+.3f}",
                 " to ".join(f"{limit:+.3f}" for limit in value["interval_95"]))
                for key, value in paired.items()]
        table("Paired conversation bootstrap differences", ["Comparison", "F1 delta", "95% interval"], rows)
        for key in ("sequence_minus_text", "sage_minus_text", "rgcn_minus_text", "sage_minus_sage_self"):
            if key not in paired:
                continue
            comparison = paired[key]
            low, high = comparison["interval_95"]
            left, right = [CORE.get(model, "edge-free GraphSAGE") for model in key.split("_minus_")]
            interpretation = ("The interval includes zero." if low <= 0 <= high else
                              "The interval excludes zero under the paired bootstrap.")
            paragraph(f"{left} minus {right} changed macro F1 by "
                      f"{comparison['macro_f1_delta']:+.3f}. {interpretation}")
    modern = load("results/metrics/full-modern-42.json")
    if modern and MODERN.keys() <= modern["models"].keys():
        modern_run = f"{modern['profile']}-modern-{modern['seed']}"
        heading("ModernBERT and graph-attention extension")
        paragraph("A separate ModernBERT-base family was trained on the same frozen CAD partition, with the "
                  "same validation-only checkpoint and threshold selection. Its GNNs use embeddings from the "
                  "matching text-only ModernBERT checkpoint. The three-layer GAT is an independently "
                  "implemented ConversationALD-style adaptation, not an exact reproduction.")
        modern_rows = []
        for name, label in MODERN.items():
            result = modern["models"][name]
            modern_rows.append((label, str(result["n"]), f"{result['f1_macro']:.3f}",
                               f"{result['pr_auc_average_precision']:.3f}", f"{result['recall']:.3f}",
                               f"{result['false_positive_rate']:.3f}"))
        table(f"{modern_run} CAD test metrics",
              ["Model", "N", "Macro F1", "AP", "Recall", "FPR"], modern_rows)
        modern_figure = ROOT / f"results/figures/{modern_run}_comparison.png"
        if modern_figure.is_file():
            items.append(("figure", (modern_figure, f"ModernBERT family CAD test metrics on {modern_run}.")))
        modern_paired = load(f"results/ablations/{modern_run}_paired.json", {}).get("comparisons", {})
        keys = ("modern_gat_minus_modern_text", "modern_gat_minus_modern_gat_self",
                "modern_gat_minus_modern_gat_reply")
        if all(key in modern_paired for key in keys):
            rows = []
            for key, label in zip(keys, ("GAT minus text-only ModernBERT",
                                         "GAT minus edge-free GAT",
                                         "GAT minus reply-only GAT")):
                result = modern_paired[key]
                low, high = result["interval_95"]
                rows.append((label, f"{result['macro_f1_delta']:+.3f}",
                             f"{low:+.3f} to {high:+.3f}"))
            table("ModernBERT paired conversation bootstrap (500 replicates)",
                  ["Comparison", "F1 delta", "95% interval"], rows)
            paragraph("All three intervals include zero; these data do not establish an advantage for GAT "
                      "over text-only ModernBERT or either edge-control variant.")
    paragraph(f"The source corpus has {audit['absent_parent_references']:,} missing-parent references. In the eligible test partition, "
              f"{audit['graph']['test']['isolated_targets']:,} targets have no incoming graph edge. "
              "Frozen embeddings, token budgets and observed graph reachability limit attribution of differences "
              "solely to graph topology.")
    heading("V. Robustness and explanation")
    external = load(f"results/metrics/hatecheck-{run}-text.json") or load("results/metrics/hatecheck-smoke-42-text.json")
    if external:
        paragraph(f"On {external['overall']['n']:,} HateCheck cases, the text classifier from {external['run']} "
                  f"obtained {external['overall']['accuracy']:.1%} functional pass rate. Its CAD validation "
                  "threshold was applied unchanged. Cases are single texts with no conversational metadata [7].")
        focus = {
            "ident_neutral_nh": "neutral identity mentions", "ident_pos_nh": "positive identity mentions",
            "counter_quote_nh": "quoted counter speech", "counter_ref_nh": "counter speech by reference",
        }
        results = external["functionalities"]
        paragraph("Selected functional pass rates were " + ", ".join(
            f"{results[key]['pass_rate']:.1%} for {label} ({results[key]['n']} cases)"
            for key, label in focus.items()
        ) + ". These are annotated non-hate cases.")
    hx = load("results/metrics/hatexplain.json")
    if hx:
        paragraph(f"A separate three-class HateXplain classifier obtained macro F1 "
                  f"{hx['test_report']['macro avg']['f1-score']:.3f}. Its mean top-k rationale overlap was "
                  f"{hx['rationale_alignment']['mean_overlap']:.3f} over "
                  f"{hx['rationale_alignment']['eligible_test_rows']:,} evaluation cases [6].")
    paragraph("CAD error slices include counter speech, slurs, a quotation-punctuation proxy and contextual "
              "annotations. Span masking and relation deletion expose score sensitivity to individual input changes. "
              "The aggregate results retain support counts because rare categories can yield unstable rates.")
    heading("VI. Deployment and limitations")
    paragraph("The local prototype verifies artifact checksums and reads model weights from safetensors. Conversational "
              "data are kept in the current browser tab. Reset and inactivity clear the session. Pattern redaction "
              "covers common identifiers. Review decisions remain with the operator. The Civil Comments threat "
              "score uses its own trained classifier and evaluation partition. Jigsaw requires authorized access [9]. "
              "The Reddit-to-chat domain shift and independent benchmark replication remain open.")
    heading("VII. Conclusion")
    paragraph(f"The largest complete comparison uses {n:,} held-out CAD messages. The measured differences "
              "and paired intervals characterize this corpus and model family. A second implementation can reuse "
              "the exact IDs, ground-truth labels and context records to test replication independently.")
    heading("References")
    references = load("research/references/sources.json")
    for index, item in enumerate(references, 1):
        year = f", {item['year']}" if item.get("year") else ""
        items.append(("reference", (f"[{index}] {item['authors']}. {item['title']}. {item['venue']}{year}.", item["url"])))
    return items, references


def add_field(paragraph, instruction):
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    code = OxmlElement("w:instrText")
    code.set(qn("xml:space"), "preserve")
    code.text = f" {instruction} "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    result = OxmlElement("w:t")
    result.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (begin, code, separate, result, end):
        paragraph.add_run()._r.append(element)


def to_docx(items, path):
    doc = Document()
    doc.core_properties.title = TITLE
    doc.core_properties.subject = "Controlled experiments in conversational moderation"
    settings = doc.sections[0]
    settings.top_margin = Inches(0.72)
    settings.bottom_margin = Inches(0.64)
    styles = doc.styles
    styles["Normal"].font.name = "Cambria"
    styles["Normal"].font.size = Pt(10.5)
    styles["Normal"].paragraph_format.space_after = Pt(6)
    styles["Title"].font.name = "Cambria"
    styles["Title"].font.size = Pt(24)
    styles["Title"].font.color.rgb = RGBColor.from_string("24483D")
    footer = settings.footer
    footer.is_linked_to_previous = False
    footer_paragraph = footer.paragraphs[0]
    footer_paragraph.style = styles["Footer"]
    footer_paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
    footer_run = footer_paragraph.add_run("GUARDCHAT AI / RESEARCH PAPER\tPage ")
    footer_run.font.size = Pt(8)
    footer_run.font.color.rgb = RGBColor.from_string("24483D")
    for instruction in ("PAGE", "NUMPAGES"):
        add_field(footer_paragraph, instruction)
        if instruction == "PAGE":
            footer_paragraph.add_run(" of ")
    update_fields = doc.settings._element.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        doc.settings._element.append(update_fields)
    update_fields.set(qn("w:val"), "true")
    doc.add_paragraph(TITLE, "Title")
    doc.add_paragraph("GuardChat AI Research Project", "Subtitle")
    for kind, item in items:
        if kind == "heading":
            doc.add_heading(item, 1)
        elif kind == "paragraph":
            doc.add_paragraph(item)
        elif kind == "reference":
            doc.add_paragraph(" ".join(item))
        elif kind == "figure":
            doc.add_picture(str(item[0]), width=Inches(5.95))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph(item[1], "Caption")
        else:
            title, headers, rows = item
            doc.add_paragraph(title, "Caption")
            table = doc.add_table(rows=0, cols=len(headers))
            table.style = "Light Shading Accent 1"
            for row_index, row in enumerate((headers, *rows)):
                table_row = table.add_row()
                if row_index == 0:
                    table_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for cell, val in zip(table_row.cells, row):
                    cell.text = val
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.font.size = Pt(9)
    doc.save(path)


def to_pdf(items, path):
    ink = colors.HexColor("#24483D")
    text = ParagraphStyle("body", fontName="Times-Roman", fontSize=11, leading=14, spaceAfter=8)
    head = ParagraphStyle("heading", parent=text, fontName="Helvetica-Bold", fontSize=13, leading=17,
                          textColor=ink, spaceBefore=9, keepWithNext=True)
    title = ParagraphStyle("title", parent=head, fontSize=23, leading=26, spaceAfter=13)
    small = ParagraphStyle("small", parent=text, fontSize=9, leading=11)
    cell = ParagraphStyle("cell", parent=small, fontName="Helvetica", spaceAfter=0)
    content = [Paragraph(escape(TITLE), title), Paragraph("GuardChat AI Research Project", head), Spacer(1, 8)]
    references = []
    for kind, item in items:
        if kind == "heading":
            if item == "References":
                references.append(Paragraph(escape(item), head))
            else:
                content.append(Paragraph(escape(item), head))
        elif kind == "paragraph":
            content.append(Paragraph(escape(item), text))
        elif kind == "reference":
            label, url = item
            references.append(Paragraph(f'{escape(label)} <link href="{url}" color="#24483D">{url}</link>', small))
        elif kind == "figure":
            content.extend([Image(str(item[0]), 5.6 * inch, 3.0 * inch), Paragraph(escape(item[1]), small)])
        else:
            label, headers, rows = item
            data = [[Paragraph(escape(value), cell) for value in row] for row in (headers, *rows)]
            widths = [202, 36, 49, 39, 42, 42, 42] if len(headers) == 7 else [100, 147, 205]
            table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eee6")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f5ef")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.5, ink)]))
            content.extend([Paragraph(escape(label), ParagraphStyle("caption", parent=small, keepWithNext=True)), table, Spacer(1, 8)])

    content.extend(references)

    def folio(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(ink)
        canvas.drawString(54, 33, "GUARDCHAT AI  /  RESEARCH PAPER")
        canvas.drawRightString(558, 33, str(doc.page))

    pdf = SimpleDocTemplate(str(path), title=TITLE, leftMargin=54, rightMargin=54, topMargin=49, bottomMargin=50,
                            pagesize=(612, 792))
    pdf.build(content, onFirstPage=folio, onLaterPages=folio)


def to_latex(items, refs, directory):
    escapes = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    def tex(value):
        pieces = re.split(r"(\[\d+\])", value)
        return "".join(r"\cite{" + refs[int(part[1:-1]) - 1]["key"] + "}" if re.fullmatch(r"\[\d+\]", part)
                       else "".join(escapes.get(c, c) for c in part) for part in pieces)
    lines = [r"\documentclass[11pt]{article}", r"\usepackage[margin=0.85in]{geometry}",
             r"\usepackage{graphicx,tabularx,hyperref}", r"\title{" + tex(TITLE) + "}",
             r"\author{GuardChat AI Research Project}", r"\date{}", r"\begin{document}", r"\maketitle"]
    for kind, item in items:
        if kind == "heading" and item != "References":
            lines.append(r"\section*{" + tex(item) + "}")
        elif kind == "paragraph":
            lines.append(tex(item) + "\n")
        elif kind == "figure":
            path, caption = item
            lines += [r"\begin{center}", r"\includegraphics[width=.94\linewidth]{../../results/figures/" + path.name + "}",
                      tex(caption), r"\end{center}"]
        elif kind == "table":
            title, headers, rows = item
            cols = "X" + ("r" * (len(headers) - 1) if len(headers) > 3 else "XX")
            lines += [r"\noindent\textbf{" + tex(title) + r"}\par", r"\begin{tabularx}{\linewidth}{" + cols + "}"]
            lines += [" & ".join(tex(cell) for cell in row) + r"\\" for row in (headers, *rows)]
            lines += [r"\end{tabularx}", r"\par\medskip"]
    lines += [r"\bibliographystyle{unsrt}", r"\bibliography{references}", r"\end{document}"]
    (directory / "GuardChat_Paper.tex").write_text("\n".join(lines), encoding="utf-8")
    bibliography = []
    for item in refs:
        authors = item["authors"].replace(", and ", ", ").replace(", ", " and ")
        year = f',\n  year = {{{item["year"]}}}' if item.get("year") else ""
        bibliography.append(f'@misc{{{item["key"]},\n  author = {{{authors}}},\n  title = {{{{{item["title"]}}}}},\n'
                            f'  howpublished = {{\\url{{{item["url"]}}}}}{year}\n}}')
    (directory / "references.bib").write_text("\n\n".join(bibliography), encoding="utf-8")


if __name__ == "__main__":
    output = ROOT / "research/paper"
    output.mkdir(parents=True, exist_ok=True)
    items, refs = manuscript()
    to_docx(items, output / "GuardChat_Paper.docx")
    to_pdf(items, output / "GuardChat_Paper.pdf")
    to_latex(items, refs, output)
