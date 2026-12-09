"""Render the SI 671 follow-up report from saved experiment outputs."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from report import ACCENT, INK, MUTED, ORANGE, Page, number, pct, plt
from matplotlib.backends.backend_pdf import PdfPages


OVERLAPS = ("0", "1", "2")
METRICS = {"minilm": "MiniLM", "tfidf": "TF–IDF"}
VARIANTS = {
    "masked": ("Masked text", ACCENT, "o"),
    "templates_removed": ("Stock phrases removed", ORANGE, "s"),
    "matched_random": ("Matched random deletion", MUTED, "^"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_metric(result):
    rows = {(row["metric"], row["variant"]): row for row in result["metrics"]}
    if set(rows) != {(metric, variant) for metric in METRICS for variant in VARIANTS}:
        raise ValueError("Expected all metric-by-variant conditions in rq23.json")
    for row in rows.values():
        mean = row["mean_by_overlap"]
        if set(mean) != set(OVERLAPS) or not np.isclose(
            mean["2"] - mean["0"], row["gap_2_minus_0"]
        ):
            raise ValueError("RQ2 overlap means and reported contrast are inconsistent")
    return rows


def draw_overlap(pdf, analysis, page_number):
    page = Page(pdf, page_number, "Follow-up | Card sensitivity")
    page.title("Shared cards and text similarity")
    data = analysis["data"]
    rows = by_metric(analysis)
    counts = data["n_pairs_by_shared_card"]
    pair_n = ", ".join(f"{key} shared: {counts[key]:,}" for key in OVERLAPS)
    page.paragraph(
        f"The fixed-prompt Dendory corpus contained {data['n_total']:,} readings. We used "
        f"{data['n_discovery']:,} for phrase discovery and held out "
        f"{data['n_heldout']:,} from {data['test_combo_count']:,} unordered draws. "
        f"{data['n_eligible']:,} held-out readings were eligible for the pair comparison. "
        f"The fixed pair graph contained {pair_n}."
    )
    page.paragraph(
        "We masked card names and suit labels, then compared cosine similarity. Frozen "
        "MiniLM was the main measure and vocabulary-based TF–IDF was a check. The null "
        "shuffles complete texts over reading IDs while holding card-overlap groups and "
        "pair endpoints fixed. This keeps all edges incident on a reading together."
    )
    axis = page.chart(height=0.22)
    for variant, (label, color, marker) in VARIANTS.items():
        mean = rows["minilm", variant]["mean_by_overlap"]
        axis.plot(range(3), [mean[key] for key in OVERLAPS],
                  label=label, color=color, marker=marker, linewidth=1.65)
    axis.set_xticks(range(3))
    axis.set_xlabel("Number of shared cards", color=MUTED, fontsize=8.5)
    axis.set_ylabel("Mean MiniLM cosine", color=MUTED, fontsize=8.5)
    axis.legend(loc="best", fontsize=8.1, frameon=False)
    page.caption("Each line uses the same held-out reading pairs. The vertical scale shows the observed means.")
    page.table(
        ("Representation", "Text condition", "0 shared", "1 shared", "2 shared", "Gap", "p"),
        [
            (
                METRICS[metric],
                VARIANTS[variant][0],
                *(number(rows[metric, variant]["mean_by_overlap"][key], 4) for key in OVERLAPS),
                number(rows[metric, variant]["gap_2_minus_0"], 4),
                number(rows[metric, variant]["permutation"]["p_one_sided"], 3),
            )
            for metric in METRICS for variant in VARIANTS
        ],
        (0.14, 0.26, 0.12, 0.12, 0.12, 0.13, 0.11),
    )
    repeats = rows["minilm", "masked"]["permutation"]["repeats"]
    page.caption(
        f"Gap is the mean for two shared cards minus the mean for zero. The one-sided "
        f"permutation p-values use {repeats:,} permutations per condition. The p-values "
        "test the association within each condition."
    )
    page.finish()


def draw_ablation(pdf, analysis, page_number):
    page = Page(pdf, page_number, "Follow-up | Phrase removal")
    page.title("Do stock phrases explain the card signal?")
    data, ablation = analysis["data"], analysis["ablation"]
    rows = by_metric(analysis)
    words_before = ablation["words_before"]
    removed_share = ablation["words_removed"] / words_before if words_before else None
    page.paragraph(
        f"We froze {len(ablation['frozen_phrases']):,} stock phrases in the discovery split. "
        f"In the held-out analysis, these phrases occurred in "
        f"{ablation['readings_affected']:,} of {data['n_heldout']:,} held-out readings. "
        f"Removing them deleted {ablation['words_removed']:,} of {words_before:,} "
        f"analysis tokens ({pct(removed_share, 2)})."
    )
    page.paragraph(
        f"We compared that targeted deletion to {ablation['random_repeats']:,} matched "
        "random deletions. The random counterpart removed the same number of words "
        "within each corresponding span. All comparisons used fixed pairs and a fixed "
        "representation within each metric."
    )
    contrasts = {item["metric"]: item for item in ablation["contrasts"]}
    page.table(
        ("Representation", "Masked gap", "Phrase-removal gap", "Random deletion gap",
         "Phrase minus random"),
        [
            (
                METRICS[metric],
                *(number(rows[metric, variant]["gap_2_minus_0"], 4) for variant in VARIANTS),
                f"{contrasts[metric]['removed_minus_random']:+.4f}",
            )
            for metric in METRICS
        ],
        (0.18, 0.19, 0.22, 0.21, 0.20),
    )
    page.caption(
        "A positive phrase-minus-random value means targeted removal leaves a stronger "
        "shared-card signal than deletion of the same amount of text at random positions."
    )
    page.heading("Observed changes")
    for metric in METRICS:
        item = contrasts[metric]
        baseline = rows[metric, "masked"]["gap_2_minus_0"]
        removed = rows[metric, "templates_removed"]["gap_2_minus_0"]
        random = rows[metric, "matched_random"]["gap_2_minus_0"]
        if not np.allclose(
            [removed - baseline, random - baseline, removed - random],
            [item["removed_minus_masked"], item["random_minus_masked"], item["removed_minus_random"]],
        ):
            raise ValueError(f"Inconsistent RQ3 contrast for {metric}")
        gaps = item["random_replicate_gaps"]
        page.paragraph(
            f"{METRICS[metric]} change from the masked baseline was "
            f"{item['removed_minus_masked']:+.4f} after phrase removal and "
            f"{item['random_minus_masked']:+.4f} after random deletion. The random "
            f"replicate gaps ranged from {min(gaps):.4f} to {max(gaps):.4f}."
        )
    page.paragraph(
        "The masked pair contrast measures an association with card overlap. Differences "
        "between deletion variants are descriptive. They apply to the frozen stock-phrase "
        "list and do not establish practical equivalence across variants."
    )
    page.finish()


SECTIONS = {
    "unchanged": "Fixed cards 1+2",
    "card1": "Fixed card 1",
    "card2": "Fixed card 2",
    "card3": "Swapped card 3",
    "overall": "Overall summary",
    "whole": "Whole response",
}


def draw_controlled(pdf, result, page_number):
    page = Page(pdf, page_number, "Follow-up | Controlled generation")
    page.title("What changes when one card changes?")
    design = result["design"]
    sections = {row["section"]: row for row in result["sections"]}
    primary = sections[result["primary_section"]]
    if set(sections) != SECTIONS.keys():
        raise ValueError("Missing one or more RQ4 scoring sections")
    for row in sections.values():
        if not np.isclose(row["same_mean"] - row["swap_mean"], row["gap_mean"], atol=1e-7):
            raise ValueError("RQ4 gap does not match same-minus-swap means")
    page.paragraph(
        f"An anchor held the first two cards fixed. We compared repeated generations "
        f"from the original draw with generations where only the third card changed, "
        f"using the same structured prompt. {design['model']} ({design['quantization']}) "
        f"produced {design['accepted_readings']:,} accepted responses out of "
        f"{design['requested_readings']:,} requested across {design['n_anchors']:,} anchors. "
        f"Temperature {design['temperature']}, top-p {design['top_p']}, plan seed {design['seed']}."
    )
    page.paragraph(
        "Each anchor used two seeds in both conditions. We averaged A1/A2 and B1/B2 "
        "for same-draw similarity and A1/B2 and A2/B1 for swapped-draw similarity. "
        "Scores are masked MiniLM cosines. The first two card sections are the primary outcome."
    )
    rows = [sections[key] for key in SECTIONS]
    axis = page.chart(height=0.16)
    means = np.array([row["gap_mean"] for row in rows])
    limits = np.array([row["bootstrap_95"] for row in rows])
    axis.axvline(0, color=MUTED, alpha=0.65, linewidth=0.8)
    axis.errorbar(means, range(len(rows)),
                  xerr=np.maximum(0, np.vstack((means - limits[:, 0], limits[:, 1] - means))),
                  fmt="o", color=ACCENT, capsize=3, markersize=4.5)
    axis.set_yticks(range(len(rows)), list(SECTIONS.values()), fontsize=7.8)
    axis.invert_yaxis()
    axis.set_xlabel("Same-draw minus swapped-draw cosine similarity", color=MUTED, fontsize=8.4)
    page.caption("Intervals resample whole anchors. Positive gaps mean a higher within-draw similarity.")
    page.table(
        ("Section", "Same draw", "Swapped draw", "Mean gap", "95% interval", "p"),
        [
            (
                SECTIONS[row["section"]], number(row["same_mean"]),
                number(row["swap_mean"]), f"{row['gap_mean']:+.3f}",
                f"[{row['bootstrap_95'][0]:.3f}, {row['bootstrap_95'][1]:.3f}]",
                number(row["sign_flip_p_two_sided"], 4),
            )
            for row in rows
        ],
        (0.24, 0.13, 0.15, 0.14, 0.20, 0.14)
    )
    lower, upper = primary["bootstrap_95"]
    inference = (
        "The interval includes zero, so the direction of the average spillover remains uncertain."
        if lower <= 0 <= upper else
        "The interval excludes zero in this sample."
    )
    page.caption(
        f"The fixed-card mean gap is {primary['gap_mean']:+.3f}; "
        f"{primary['positive_anchors']:,}/{primary['n_anchors']:,} anchors had positive gaps. "
        f"{inference} The remaining outcomes are exploratory. "
        "p is the two-sided anchor sign-flip result."
    )
    page.finish()


def draw_templates(pdf, result, analysis, page_number):
    page = Page(pdf, page_number, "Follow-up | Recurring language")
    page.title("Recurring phrases and card influence", size=25)
    page.paragraph("Yue Yu, Xiaowei Chen", size=11.5)
    templates = result["templates"]
    if result["n_heldout"] != analysis["data"]["n_heldout"]:
        raise ValueError("RQ1 and RQ2 use different held-out reading counts")
    page.paragraph(
        f"We split the English Dendory corpus by unordered three-card combination. "
        f"Phrase and sentence discovery used {result['n_discovery']:,} readings, with "
        f"{result['n_heldout']:,} held out. Card identities and suit terms were masked "
        "before text features were built.",
        size=9.8,
    )
    page.heading("RQ1 | Phrase reuse across different draws")
    page.paragraph(
        f"Apriori-style support pruning retained {result['n_frequent_phrases']:,} phrases "
        f"and {result['n_frequent_itemsets']:,} phrase pairs at a discovery support "
        f"threshold of {pct(result['min_support'])}. We froze "
        f"{result['n_frozen_phrases']:,} candidate phrases for RQ3 and tested recurrence "
        f"on {result['heldout_disjoint_pairs']:,} held-out pairs with zero shared cards.",
        size=9.8,
    )
    page.table(
        ("Phrase", "Discovery support", "Held-out support", "Disjoint pairs"),
        [
            (
                row["phrase"],
                pct(row["discovery_support"]),
                pct(row["heldout_support"]),
                f"{row['heldout_disjoint_pair_count']:,}",
            )
            for row in result["top_phrases"][:5]
        ],
        (0.39, 0.20, 0.20, 0.21),
    )
    page.caption(
        "Support is the fraction of readings containing the phrase. The last column counts "
        "zero-overlap pairs in which both texts contain it."
    )
    page.heading("Near-duplicate sentences")
    page.paragraph(
        f"The discovery split yielded {templates['n_representatives']:,} sentence "
        f"representatives. We matched frozen representatives using exact three-word "
        f"shingle Jaccard at {templates['jaccard_threshold']:.2f}, requiring zero shared cards. "
        f"{templates['n_heldout_matched_sentences']:,} held-out sentences matched, covering "
        f"{pct(templates['heldout_sentence_coverage'], 2)} of held-out sentences. "
        f"At least one match appeared in {templates['n_heldout_matched_readings']:,} "
        f"held-out readings ({pct(templates['heldout_reading_coverage'], 2)}).",
        size=9.8,
    )
    page.caption(
        "Sentence coverage describes reuse under a literal shingle criterion. "
        "Short phrase reuse and near-duplicate sentence coverage answer different questions."
    )
    page.paragraph("Source corpus: Dendory/tarot (Hugging Face).", size=8.6, color=MUTED,
                   url="https://huggingface.co/datasets/Dendory/tarot")
    page.finish()


def draw_conclusions(pdf, controlled, page_number):
    page = Page(pdf, page_number, "Follow-up | Interpretation and reproducibility")
    page.title("What the experiments establish")
    sections = {row["section"]: row for row in controlled["sections"]}
    page.paragraph(
        "RQ1 established cross-draw reuse of short phrases under an exact matching rule. "
        "RQ2 found increasing text similarity with increasing card overlap after masking card names. "
        "RQ3 showed the association persisted after removing the frozen set of frequent phrases. "
        "Together, the results support recurring phrasing alongside sensitivity to card overlap."
    )
    page.paragraph(
        "RQ4 isolated one third-card substitution with a repeated-generation control. "
        f"The whole-response similarity gap was {sections['whole']['gap_mean']:+.3f}. "
        f"The third-card section gave a gap of {sections['card3']['gap_mean']:+.3f}, "
        "while the first two sections and the closing summary had intervals spanning zero. "
        "For this prompt, the clearest change was in the replaced card's own section."
    )
    page.heading("Scope and follow-up")
    page.paragraph(
        "RQ1–RQ3 use one older English corpus. The overlap gap is a change in cosine similarity "
        "and does not estimate a share of text explained by the cards. The deletion experiment "
        "covers the observed phrases in the frozen list, and the sentence check uses a strict "
        "shingle rule. RQ4 uses 12 anchors, one model, and a prompt that asks for separate "
        "card sections. A larger study could vary which card changes and compare the same draws "
        "under structured and free-form prompts.",
        size=9.7,
    )
    page.heading("Reproduce and inspect")
    page.paragraph(
        "From the project root, run python followup/run_rq123.py --section all with the original "
        "corpus and cached MiniLM. Run python followup/local_generate.py --score-only to rescore "
        "the saved RQ4 JSONL. Run python followup/summarize.py to rebuild the PDF. The results "
        "folder contains the frozen phrase list, held-out pair scores, generation manifest, "
        "raw completions, and per-anchor scores.",
        size=9.7,
    )
    page.paragraph(
        "Local generation resumed after memory interruptions using a smaller context and batches "
        "with prompt caching disabled. The checkpoint, prompt, seed plan, and sampling settings "
        "were held fixed. The structured fields were enforced, and the requested word limit "
        "was a prompt instruction.",
        size=9.0, color=MUTED,
    )
    page.heading("Individual contributions")
    page.paragraph("Yue Yu __________________________________________", size=9.6, gap=0.008)
    page.paragraph("Xiaowei Chen _____________________________________", size=9.6, gap=0.013)
    page.heading("Sources and AI attribution")
    for label, url in (
        ("Agrawal and Srikant (1994). Fast Algorithms for Mining Association Rules. VLDB.",
         "https://www.vldb.org/conf/1994/P487.PDF"),
        ("Dendory (2023). Tarot dataset and generation script.",
         "https://huggingface.co/datasets/Dendory/tarot"),
        ("Sentence Transformers. all-MiniLM-L6-v2 model card.",
         "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
        ("Unsloth. Qwen3.5-2B-GGUF model card and quantized weights.",
         "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF"),
    ):
        page.paragraph(label, size=8.6, gap=0.004, url=url)
    page.paragraph(
        "OpenAI Codex assisted with research, code, experiment execution, and report drafting. "
        "Qwen3.5-2B generated the RQ4 readings.",
        size=8.6, gap=0.005,
    )
    page.finish()


def draw_report(results, analysis, output):
    templates = load(results / "rq1.json")
    controlled = load(results / "rq4.json")
    # Render in memory so an incomplete run cannot overwrite the finished report.
    document = BytesIO()
    with plt.rc_context({"pdf.fonttype": 42}):
        with PdfPages(document, metadata={
            "Title": "AI Tarot Readings | Follow-up Experiment Results",
            "Author": "Yue Yu, Xiaowei Chen",
            "Subject": "SI 671 Data Mining follow-up",
        }) as pdf:
            draw_templates(pdf, templates, analysis, 1)
            draw_overlap(pdf, analysis, 2)
            draw_ablation(pdf, analysis, 3)
            draw_controlled(pdf, controlled, 4)
            draw_conclusions(pdf, controlled, 5)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    partial.write_bytes(document.getvalue())
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = args.results
    output = args.output or results / "experiment_comparison.pdf"
    analysis = load(results / "rq23.json")
    draw_report(results, analysis, output)
    print(output)


if __name__ == "__main__":
    main()
