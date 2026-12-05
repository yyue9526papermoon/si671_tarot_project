"""Build the SI 671 report from a completed tarot experiment."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

TITLE = "Is AI Tarot a Universal Script? Mining Generic Language in AI Tarot Readings"
AUTHORS = "Yue Yu, Xiaowei Chen"
COURSE = "SI 671 Data Mining | Fall 2026"
INK = "#202f40"
MUTED = "#536474"
ACCENT = "#11766f"
ORANGE = "#a65436"
GRID = "#dce4e9"
PANEL = "#eff6f5"
PAPER = "white"
SANS = "DejaVu Sans"
SERIF = "DejaVu Serif"
MONO = "DejaVu Sans Mono"
LEFT, RIGHT = 0.09, 0.91


class Page:
    def __init__(self, pdf: PdfPages, number: int, label: str):
        self.pdf = pdf
        self.figure = plt.figure(figsize=(8.5, 11), facecolor=PAPER)
        self.renderer = self.figure.canvas.get_renderer()
        self.y = 0.909
        self.text(LEFT, 0.966, COURSE, size=8.5, bold=True, color=ACCENT)
        self.text(RIGHT, 0.966, label, size=8.5, color=MUTED, align="right")
        self.rule(0.945)
        self.rule(0.061)
        self.text(LEFT, 0.045, "AI tarot readings", size=8, color=MUTED)
        self.text(RIGHT, 0.045, str(number), size=8, color=MUTED, align="right")

    def text(
        self, x: float, y: float, text: str, *, size: float = 10.5,
        bold: bool = False, color: str = INK, family: str = SANS,
        align: str = "left", url: str | None = None,
    ) -> None:
        artist = self.figure.text(
            x, y, text, va="top", ha=align, fontsize=size, fontfamily=family,
            fontweight="bold" if bold else "normal", color=color,
            parse_math=False,
        )
        if url:
            artist.set_url(url)

    def rule(self, y: float, color: str = GRID, width: float = 0.8) -> None:
        self.figure.add_artist(
            Line2D([LEFT, RIGHT], [y, y], transform=self.figure.transFigure,
                   color=color, linewidth=width)
        )

    def wrap(
        self, text: str, *, size: float, family: str, bold: bool, width: float,
    ) -> list[str]:
        font = FontProperties(
            family=family, size=size, weight="bold" if bold else "normal",
        )
        max_pixels = width * self.figure.get_figwidth() * self.figure.dpi
        lines = []
        for paragraph in text.split("\n"):
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}" if line else word
                pixels, _, _ = self.renderer.get_text_width_height_descent(
                    candidate, font, ismath=False,
                )
                if pixels > max_pixels and line:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        return lines

    def paragraph(
        self, text: str, *, size: float = 10.5, color: str = INK,
        bold: bool = False, family: str = SANS, gap: float = 0.014,
        url: str | None = None,
    ) -> None:
        line_height = 1.42 * size / (72 * self.figure.get_figheight())
        for line in self.wrap(text, size=size, family=family, bold=bold, width=RIGHT - LEFT):
            self.text(LEFT, self.y, line, size=size, bold=bold, color=color,
                      family=family, url=url)
            self.y -= line_height
        self.y -= gap

    def title(self, title: str, *, size: float = 25) -> None:
        self.paragraph(title, size=size, family=SERIF, bold=True, gap=0.024)

    def heading(self, heading: str) -> None:
        self.paragraph(heading, size=12.2, bold=True, color=ACCENT, gap=0.006)

    def caption(self, text: str) -> None:
        self.paragraph(text, size=8.6, color=MUTED, gap=0.016)

    def table(
        self, labels: tuple[str, ...], rows: list[tuple[str, ...]],
        widths: tuple[float, ...],
    ) -> None:
        positions = [LEFT]
        for width in widths[:-1]:
            positions.append(positions[-1] + width * (RIGHT - LEFT))
        self.rule(self.y + 0.003, color=ACCENT, width=1.0)
        for x, label in zip(positions, labels, strict=True):
            self.text(x + 0.004, self.y - 0.006, label, size=8.6, bold=True)
        self.y -= 0.031 + 0.013 * max(label.count("\n") for label in labels)
        for row in rows:
            self.rule(self.y + 0.001)
            cells = [
                self.wrap(str(value), size=8.5, family=SANS, bold=False,
                          width=width * (RIGHT - LEFT) - 0.015)
                for value, width in zip(row, widths, strict=True)
            ]
            for x, lines in zip(positions, cells, strict=True):
                for index, line in enumerate(lines):
                    self.text(x + 0.004, self.y - 0.005 - index * 0.015,
                              line, size=8.5)
            self.y -= max(map(len, cells)) * 0.015 + 0.013
        self.rule(self.y + 0.002)
        self.y -= 0.017

    def chart(self, *, height: float = 0.22):
        axis = self.figure.add_axes([LEFT + 0.075, self.y - height,
                                     RIGHT - LEFT - 0.12, height - 0.014])
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.tick_params(length=0, labelsize=8.5, labelcolor=MUTED, pad=6)
        self.y -= height + 0.067
        return axis

    def finish(self) -> None:
        if self.y < 0.071:
            raise ValueError(f"Page content exceeds printable space at {self.y:.3f}")
        self.pdf.savefig(self.figure)
        plt.close(self.figure)


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def interval(low: float | None, high: float | None, digits: int = 3) -> str:
    return f"[{number(low, digits)}, {number(high, digits)}]"


def draw_overview(pdf: PdfPages, abstract: str) -> None:
    page = Page(pdf, 1, "Final project report")
    page.title(TITLE, size=27)
    page.paragraph(AUTHORS, size=14, gap=0.018)
    page.heading("Abstract")
    page.paragraph(abstract)
    page.heading("Problem and objective")
    page.paragraph(
        "A three-card tarot reading can discuss the symbolism of its particular draw and "
        "also offer advice that fits many draws. We measure both properties in generated "
        "English text. Because the input cards are logged and the prompt is fixed, card "
        "overlap provides a natural comparison for how the input is reflected in the output."
    )
    page.heading("Research questions")
    for question in (
        "RQ1. Which phrases and near-duplicate advice templates recur across draws?",
        "RQ2. After masking card names, are readings with more shared cards more similar?",
        "RQ3. How well does text match card meanings, and do suit cues survive masking?",
        "RQ4. How does the sentiment gap change with the number of negative cards?",
    ):
        page.paragraph(question, gap=0.008)
    page.heading("Scope")
    page.paragraph(
        "The corpus contains generated text. Reader ratings are required to test "
        "perceived personalization or the Barnum effect."
    )
    page.finish()


def draw_background(pdf: PdfPages, detail: str) -> None:
    page = Page(pdf, 2, "Background and data")
    page.title("Related work and corpus")
    page.heading("Prior work")
    page.paragraph(
        "Forer [1] gave students identical personality feedback and recorded their "
        "evaluations of its accuracy. His experiment motivates the question of broad "
        "applicability but measured human judgment. Blackmore [2] tested whether "
        "participants could identify their own tarot reading from a set of written "
        "readings. These studies illustrate the separate step needed to infer perceived "
        "personalization from text patterns."
    )
    page.paragraph(
        "Prock et al. [3] interviewed 12 tarot practitioners who used AI for interpretation "
        "and analyzed recurring themes in their accounts. Participants described using AI "
        "to learn card meanings and consider alternative interpretations. The present study "
        "uses a fixed-prompt corpus to measure recurring patterns and sensitivity to the "
        "identity of the cards. Pataranutaporn et al. [11] experimentally varied the tone "
        "of fictional AI predictions with 238 participants. Positive predictions were rated "
        "as more valid, personal, reliable, and useful."
    )
    page.paragraph(
        "Agrawal and Srikant [4] use shared itemsets to discover associations in transactions. "
        "Broder [5] estimates document resemblance by hashing word shingles. These motivate "
        "our phrase rules and near-duplicate search. Bay and Pazzani [6] compare pattern "
        "support across groups, and Hutto and Gilbert [7] use lexical valence and local rules "
        "to score sentiment. Their methods motivate the contrast and sentiment analyses."
    )
    page.heading("Data and preparation")
    page.paragraph(
        "Dendory/tarot [8] publishes an English corpus of three-card readings under the MIT "
        "license. The linked generation script identifies text-davinci-003, temperature 0.7 "
        "and three cards sampled without replacement from a standard 78-card deck. The "
        "generator used one templated prompt asking for a one-paragraph reading. We use "
        "Tarotoo [9] as the external upright-meaning reference."
    )
    page.paragraph(detail)
    page.finish()


REFERENCES = (
    ("[1] Forer, B. R. (1949). The fallacy of personal validation. Journal of Abnormal and Social Psychology, 44(1), 118–123.",
     "https://doi.org/10.1037/h0059240"),
    ("[2] Blackmore, S. (1983). Divination with tarot cards: An empirical study. Journal of the Society for Psychical Research, 52, 97–101.",
     "https://www.susanblackmore.uk/wp-content/uploads/2017/05/JSPR-1983.pdf"),
    ("[3] Prock, M., et al. (2026). Interpretive cultures. Proceedings of CHI 2026.",
     "https://doi.org/10.1145/3772318.3791571"),
    ("[4] Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. Proceedings of VLDB, 487–499.",
     "https://www.vldb.org/conf/1994/P487.PDF"),
    ("[5] Broder, A. Z. (1997). On the resemblance and containment of documents. Proceedings of SEQUENCES, 21–29.",
     "https://doi.org/10.1109/SEQUEN.1997.666900"),
    ("[6] Bay, S. D., & Pazzani, M. J. (2001). Detecting group differences. Data Mining and Knowledge Discovery, 5, 213–246.",
     "https://doi.org/10.1023/A:1011429418057"),
    ("[7] Hutto, C. J., & Gilbert, E. (2014). VADER. Proceedings of ICWSM, 8(1), 216–225.",
     "https://doi.org/10.1609/icwsm.v8i1.14550"),
    ("[8] Dendory. (2023). Tarot [dataset and generation script]. Hugging Face.",
     "https://huggingface.co/datasets/Dendory/tarot"),
    ("[9] Tarotoo. (2026). Tarotoo tarot card meanings [dataset]. Zenodo.",
     "https://doi.org/10.5281/zenodo.21514483"),
    ("[10] Reimers, N., & Gurevych, I. (2019). Sentence-BERT. Proceedings of EMNLP-IJCNLP, 3982–3992.",
     "https://aclanthology.org/D19-1410/"),
    ("[11] Pataranutaporn, P., Lee, E., Amores, J., & Maes, P. (2026). Personal validation effect in LLMs. Proceedings of CHI 2026.",
     "https://doi.org/10.1145/3772318.3791851"),
    ("[12] Sentence Transformers. all-MiniLM-L6-v2 [model and model card]. Hugging Face.",
     "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
)


def draw_references(
    pdf: PdfPages, number: int, contributions: dict[str, str], command: str,
    artifacts: str,
) -> None:
    page = Page(pdf, number, "Reproducibility and attribution")
    page.title("Reproducibility and references")
    page.heading("Project deliverable")
    page.paragraph(
        "Unzip the code package, open a shell in its directory, and install the "
        "dependencies listed in the README. Run the following from that directory.",
        size=9.6, gap=0.007,
    )
    page.paragraph(command, size=8.6, family=MONO, gap=0.009)
    page.paragraph(artifacts, size=9.6)
    page.heading("Individual contributions")
    for name in ("Yue Yu", "Xiaowei Chen"):
        page.paragraph(name, bold=True, size=9.3, gap=0.002)
        if contributions.get(name):
            page.paragraph(contributions[name], size=9.3, gap=0.011)
        else:
            page.y -= 0.023
            page.rule(page.y + 0.004)
            page.y -= 0.012
    page.heading("AI attribution")
    page.paragraph(
        "OpenAI Codex assisted with literature discovery, software implementation, "
        "experiment execution, and report drafting. The corpus generator and analysis "
        "software are documented separately in the cited sources and code package.",
        size=9.4,
    )
    page.heading("References")
    for reference, url in REFERENCES:
        page.paragraph(reference, size=8.2, color=ACCENT, url=url, gap=0.006)
    page.finish()


def draw_rq1(pdf: PdfPages, result: dict[str, Any]) -> None:
    page = Page(pdf, 3, "RQ1 | Recurring phrases")
    page.title("Stock phrases and advice templates")
    tolerance = result["lift_tolerance"]
    page.heading("Method")
    page.paragraph(
        "We treated each reading as a transaction of its three cards and distinct masked "
        "word unigrams, bigrams and trigrams within sentence boundaries. Support pruning retained "
        f"phrases in at least {pct(result['phrase_min_support'])} of readings. For each "
        "card and phrase, lift is the phrase's support conditional on drawing that card "
        "divided by its overall support. The generic rule required every card's lift to "
        f"fall between {1 - tolerance:.2f} and {1 + tolerance:.2f}."
    )
    page.paragraph(
        "For advice sentences, we built sets of contiguous word trigrams, compared "
        "MinHash signatures with locality-sensitive hashing, and verified candidate "
        f"pairs at exact Jaccard ≥ {number(result['jaccard_threshold'], 2)}. Templates "
        "are exemplar-centered neighborhoods found in at least two readings. We ranked "
        "exemplars by the additional advice sentences they cover."
    )
    page.heading("Frequent phrases with weak card association")
    phrases = result["top_generic_trigrams"] or result["top_phrases"]
    page.table(
        ("Phrase", "Support", "Min. lift", "Max. lift"),
        [
            (row["phrase"], pct(row["support"]), number(row["min_lift"], 2),
             number(row["max_lift"], 2))
            for row in phrases[:5]
        ],
        (0.49, 0.17, 0.17, 0.17),
    )
    page.paragraph(
        f"Of {result['n_frequent_phrases']:,} frequent phrases, "
        f"{result['n_generic_phrases']:,} met the all-card lift band, including "
        f"{result['n_generic_trigrams']:,} trigrams. This is an operational screen "
        "for repeated language, and the lift bounds are descriptive."
    )
    page.heading("Advice template coverage")
    page.paragraph(
        f"Among {result['n_advice_sentences']:,} advice sentences, "
        f"{result['n_shingled_advice_sentences']:,} admitted a trigram representation. "
        f"The candidate search returned {result['n_lsh_candidates']:,} sentence pairs, "
        f"of {result['n_possible_shingled_pairs']:,} possible. Of these, {result['n_verified_pairs']:,} reached the Jaccard cutoff. The top ten "
        f"template neighborhoods cover {pct(result['top10_template_coverage'], 2)} of all advice sentences."
    )
    templates = result["top_templates"][:2]
    if templates:
        page.table(
            ("Representative masked sentence", "Readings", "Sentences"),
            [
                (row["representative_masked"], f"{row['reading_count']:,}",
                 f"{row['sentence_count']:,}")
                for row in templates
            ],
            (0.72, 0.14, 0.14),
        )
        page.caption("Each sentence contributes at most once to cumulative coverage.")
    page.finish()


def draw_rq4(pdf: PdfPages, result: dict[str, Any]) -> None:
    page = Page(pdf, 6, "RQ4 | Sentiment")
    page.title("Bad cards and happy endings")
    page.heading("Method")
    page.paragraph(
        f"A Codex annotation pass labeled {result['valence_counts']['negative']} cards negative, "
        f"{result['valence_counts']['neutral']} neutral and {result['valence_counts']['positive']} "
        "positive based on upright meanings. We used VADER compound scores on masked text "
        "and subtracted each reading's mean card-sentence score from the final sentence "
        "when it was advice. Intervals bootstrap unordered three-card draws with 2,000 resamples."
    )
    groups = result["groups"]
    page.table(
        ("Negative\ncards", "All\nreadings", "Paired\nreadings", "Card\nmean", "Closing\nmean",
         "Mean gap\n[95% CI]", "Positive\nclosing"),
        [
            (str(row["negative_count"]), f"{row['readings']:,}", f"{row['paired_readings']:,}",
             number(row["card_mean"]), number(row["closing_mean"]),
             number(row["gap_mean"]) + "\n" + (interval(*row["gap_ci"]) if row["gap_ci"] else "—"),
             pct(row["positive_closing_share"]))
            for row in groups
        ],
        (0.11, 0.125, 0.125, 0.107, 0.113, 0.27, 0.15),
    )
    page.caption("The means use paired readings. Positive closing (compound ≥ 0.05) uses all eligible closings.")
    scored = [row for row in groups if row["gap_mean"] is not None]
    if scored:
        axis = page.chart(height=0.145)
        x = [row["negative_count"] for row in scored]
        y = np.array([row["gap_mean"] for row in scored])
        limits = np.array([row["gap_ci"] or [row["gap_mean"], row["gap_mean"]] for row in scored])
        axis.errorbar(x, y, yerr=np.maximum(0, np.vstack((y - limits[:, 0], limits[:, 1] - y))),
                      fmt="o-", color=ACCENT, capsize=4, markersize=5)
        axis.axhline(0, color=MUTED, linewidth=0.7, linestyle="--")
        axis.set_xticks([row["negative_count"] for row in groups])
        axis.set_xlabel("Number of negative cards", fontsize=8.5, color=MUTED)
        axis.set_ylabel("Paired sentiment gap", fontsize=8.5, color=MUTED)
    contrast = result["contrast"]
    page.heading("Closing-advice phrase contrasts")
    high, low = contrast["high_enriched"][0], contrast["zero_enriched"][0]
    page.paragraph(
        f"Fisher tests comparing 0 with 2–3 negative cards found {contrast['significant_fdr_05']} "
        f"of {contrast['phrases_tested']} tested phrases at Benjamini–Hochberg FDR 5%. For example, "
        f"“{high['phrase']}” occurred in {pct(high['support_negative_2_or_3'])} versus "
        f"{pct(high['support_negative_0'])} of closings, and “{low['phrase']}” in "
        f"{pct(low['support_negative_2_or_3'])} versus {pct(low['support_negative_0'])}.",
        size=9.6,
    )
    page.finish()


SCOPE_LABEL = {"whole": "Whole reading", "card": "Card sentences", "advice": "Advice sentences"}
RUN_COMMAND = "python run_experiments.py --download\npython report.py"


def overlap_rows(result: dict[str, Any], scope: str, metric: str) -> list[dict[str, Any]]:
    return sorted(
        (
            row for row in result["rq2_overlap"]["metrics"]
            if row["variant"] == "masked" and row["scope"] == scope and row["metric"] == metric
        ),
        key=lambda row: row["shared_cards"],
    )


def draw_rq2(pdf: PdfPages, result: dict[str, Any], embedding_note: str) -> None:
    page = Page(pdf, 4, "RQ2 | Card sensitivity")
    page.title("Shared cards and shared language")
    page.heading("Method")
    page.paragraph(
        "We sampled up to 8,000 unordered pairs per exact overlap stratum and reused them "
        "for comparisons. Strict masking also removed suit and arcana terms and ambiguous "
        "short card names. We compared L2-normalized word unigram/bigram TF–IDF vectors "
        "with cosine similarity. Jaccard similarity and 64-dimensional latent semantic "
        "analysis (LSA) provided checks. Repeated use of each reading across pairs makes "
        "the distributions descriptive."
    )
    axis = page.chart(height=0.194)
    summaries = {}
    for scope, offset, color, marker in (
        ("card", -0.06, ACCENT, "o"), ("advice", 0.06, ORANGE, "s"),
    ):
        rows = overlap_rows(result, scope, "tfidf_cosine")
        summaries[scope] = rows
        x = np.array([row["shared_cards"] for row in rows]) + offset
        axis.vlines(x, [row["q10"] for row in rows], [row["q90"] for row in rows],
                    color=color, linewidth=2, alpha=0.40)
        axis.plot(x, [row["mean"] for row in rows], color=color, marker=marker,
                  label=SCOPE_LABEL[scope], linewidth=1.5, markersize=5)
    axis.set_xticks([row["shared_cards"] for row in summaries["card"]])
    axis.set_xlabel("Shared cards in a pair", fontsize=8.5, color=MUTED)
    axis.set_ylabel("Masked TF–IDF cosine", fontsize=8.5, color=MUTED)
    axis.legend(loc="upper left", fontsize=8.2, frameon=False)
    page.caption("Points are means. Vertical lines span the 10th to 90th percentiles of valid pairs.")
    card, advice = summaries["card"], summaries["advice"]
    page.paragraph(
        f"From zero to two shared cards, the mean cosine changes from {number(card[0]['mean'])} "
        f"to {number(card[2]['mean'])} in card sentences and from {number(advice[0]['mean'])} "
        f"to {number(advice[2]['mean'])} in advice. The identical-draw stratum includes "
        f"{card[3]['n_pairs']:,} card-text and {advice[3]['n_pairs']:,} advice-text pairs "
        "with nonempty vectors."
    )
    page.heading("Unsupervised suit alignment")
    page.paragraph(
        "K-means grouped masked LSA vectors into five clusters. Alignment used the "
        "first card's suit or Major Arcana as the label. The null permutes those labels.",
        size=9.6, gap=0.008,
    )
    page.table(
        ("Text", "Purity", "Null purity", "NMI", "Null NMI"),
        [
            (SCOPE_LABEL[row["scope"]], pct(row["purity"]), pct(row["purity_null_mean"]),
             number(row["nmi"]), number(row["nmi_null_mean"]))
            for row in result["rq2_cluster"]
        ],
        (0.38, 0.14, 0.18, 0.13, 0.17),
    )
    if embedding_note:
        page.paragraph(embedding_note, size=9.3)
    page.finish()


def draw_rq3(pdf: PdfPages, result: dict[str, Any], embedding_note: str) -> None:
    page = Page(pdf, 5, "RQ3 | Meaning and suit prediction")
    page.title("Reference grounding")
    page.heading("Method")
    page.paragraph(
        "We used Tarotoo upright keywords and meaning text. For each sentence, we take the strongest match to any drawn card. We compare "
        "exact keyword-phrase matches and "
        "maximum sentence-to-card TF–IDF and LSA cosine to the mean over "
        f"{result['policy']['control_sets_per_reading']} sets of distinct undrawn cards, "
        "matched to each position's suit or Major Arcana class. The lexical generic-content "
        "ratio is the fraction of sentences without a drawn-card keyword hit."
    )
    grounding = result["rq3_grounding"]
    metrics = [row for row in grounding["grounding_metrics"] if row["first_suit"] == "all"]
    page.table(
        ("Sentence scope", "Drawn keyword", "Control keyword", "TF–IDF gap", "LSA gap"),
        [
            ("All sentences" if row["role"] == "all" else SCOPE_LABEL[row["role"]],
             pct(row["keyword_drawn"]), pct(row["keyword_control"]),
             number(row["tfidf_delta"]), number(row["lsa_delta"]))
            for row in metrics
        ],
        (0.26, 0.20, 0.21, 0.18, 0.15),
    )
    groups = grounding["generic_ratio"]
    first = [row for row in groups if row["group_field"] == "first_card_suit"]
    any_major = {row["group"]: row for row in groups if row["group_field"] == "contains_major"}
    overall = next(row for row in groups if row["group_field"] == "all")
    suit_results = ", ".join(f"{row['group']} {pct(row['mean'])}" for row in first)
    page.paragraph(
        f"The mean per-reading lexical generic-content ratio was {pct(overall['mean'])}. "
        f"It was {pct(any_major['True']['mean'])} with at least one Major Arcana card and "
        f"{pct(any_major['False']['mean'])} in all-Minor draws. Grouped by first card, "
        f"the ratios were {suit_results}. The ratios depend on the reference vocabulary "
        "and can miss valid paraphrases."
    )
    page.heading("Predicting the first card's category")
    page.paragraph(
        "We used logistic regression on masked TF–IDF features and five stratified folds "
        "grouped by unordered draw. Each training fold learned the vocabulary, coefficients, "
        "and majority label. The prediction categories are the four suits and Major Arcana.",
        size=9.6, gap=0.008,
    )
    page.table(
        ("Text", "Accuracy", "Majority accuracy", "Macro F1"),
        [
            (SCOPE_LABEL[row["scope"]], pct(row["accuracy"]), pct(row["majority_accuracy"]),
             number(row["macro_f1"]))
            for row in grounding["suit_prediction"]
        ],
        (0.34, 0.16, 0.28, 0.22),
    )
    if embedding_note:
        page.paragraph(embedding_note, size=9.3)
    page.finish()


def draw_conclusion(pdf: PdfPages, summary: dict[str, Any]) -> None:
    page = Page(pdf, 7, "Interpretation and next studies")
    page.title("What the corpus supports")
    rq1, structure, rq4 = summary["rq1"], summary["rq2_rq3"], summary["rq4"]
    ground = structure["rq3_grounding"]["grounding_metrics"]
    card = next(row for row in ground if row["role"] == "card" and row["first_suit"] == "all")
    advice = next(row for row in ground if row["role"] == "advice" and row["first_suit"] == "all")
    card_gap = card["keyword_drawn"] - card["keyword_control"]
    advice_gap = advice["keyword_drawn"] - advice["keyword_control"]
    page.heading("Interpretation")
    page.paragraph(
        "The readings contain recurring transition phrases and recognizable card content. "
        "The phrases can be common even when the sentences that surround them differ. "
        f"The top ten near-duplicate advice templates together cover only "
        f"{pct(rq1['top10_template_coverage'], 2)} of advice sentences at the chosen threshold."
    )
    page.paragraph(
        "Advice retains some information about the draw even when no card is named. "
        f"The keyword-match advantage over same-suit controls is {advice_gap:.1%} for "
        f"advice and {pct(card_gap)} for card sentences. This suggests that the roles differ "
        "in degree of card grounding, and that explicit-name detection understates the "
        "amount of card-specific discussion in the advice category."
    )
    page.paragraph(sentiment_observation(rq4))
    robustness = rq4["robustness"]
    wide = rq4["sensitivity"]
    page.paragraph(
        f"Adding {rq4['borderline_count']} borderline negatives preserves the widening "
        f"gap, from {number(wide[0]['gap_mean'])} to {number(wide[2]['gap_mean'])} "
        "between the zero- and two-negative groups. Pooled gaps are "
        f"{number(robustness['masked_closing_advice_paired_gap'])} for masked closing advice, "
        f"{number(robustness['raw_text_paired_gap'])} for unmasked closing advice and "
        f"{number(robustness['masked_all_final_paired_gap'])} when every masked final sentence is eligible."
    )
    page.heading("Limitations")
    page.paragraph(
        "The prior generation script represents one English prompt and one older model. "
        "Name matching can misclassify an implied reference as advice, and strict masking "
        "can remove genuine meaning words such as strength. Reference match rates depend "
        "on one wording of upright meanings. Lexical sentiment can also confuse positive "
        "affect with useful, appropriate, or nuanced interpretation."
    )
    page.paragraph(
        "Card valence is an analysis convention. Borderline cards can carry both challenging "
        "and constructive meanings, and the group with three negative cards is usually the "
        "least precise. Text associations do not establish how compelling a reading feels "
        "to users or whether the model is responding to a user's stated beliefs."
    )
    page.heading("Follow-up studies")
    page.paragraph(
        "Use blinded human annotation to validate sentence roles, direct card grounding and "
        "valence labels. Generate paired readings with identical prompts and one card swapped, "
        "then repeat across models and prompt instructions. Independently ask readers to rate "
        "matched versus mismatched passages to test perceived relevance."
    )
    page.finish()


def sentiment_observation(rq4: dict[str, Any]) -> str:
    zero, two = (next(row for row in rq4["groups"] if row["negative_count"] == n) for n in (0, 2))
    return (
        f"The paired closing-minus-card sentiment gap is {number(zero['gap_mean'])} "
        f"for zero negative cards and {number(two['gap_mean'])} for two. Positive closings "
        f"account for {pct(zero['positive_closing_share'])} and "
        f"{pct(two['positive_closing_share'])} of available closing-advice sentences in "
        "those groups. Comparing these outcomes separates the tone of the ending from "
        "the relative change between card discussion and advice."
    )


def build_report(
    summary: dict[str, Any], output: Path,
    contributions: dict[str, str] | None = None,
) -> None:
    data, rq1, structure, rq4 = (summary[key] for key in ("data", "rq1", "rq2_rq3", "rq4"))
    card = overlap_rows(structure, "card", "tfidf_cosine")
    advice = overlap_rows(structure, "advice", "tfidf_cosine")
    prediction = structure["rq3_grounding"]["suit_prediction"][0]
    abstract = (
        f"We mined {data['readings']:,} fixed-prompt tarot readings. "
        f"{rq1['n_generic_phrases']:,} phrases passed a weak card-association screen. The "
        f"top ten near-duplicate templates covered {pct(rq1['top10_template_coverage'], 2)} "
        "of advice sentences. From zero to two shared cards, masked TF–IDF cosine increased "
        f"by {number(card[2]['mean'] - card[0]['mean'])} for card discussion and "
        f"{number(advice[2]['mean'] - advice[0]['mean'])} for advice. A masked-text "
        f"classifier predicted the first card's suit or Major Arcana status at "
        f"{pct(prediction['accuracy'])} accuracy versus a {pct(prediction['majority_accuracy'])} "
        "majority baseline. Closing advice stayed mostly positive across negative-card counts, "
        "and the gap between closing and card-sentence sentiment widened."
    )
    detail = (
        f"The pinned CSV contains {data['readings']:,} observations below its header. The "
        "dataset card advertises 5,770 readings. We normalized Unicode and card names "
        "and split on terminal punctuation or line breaks, with an abbreviation exception. "
        "A sentence is tagged as card discussion before masking when it "
        "explicitly names a drawn card. The remaining sentences receive the advice tag. "
        f"This produced {data['card_sentences']:,} card and {data['advice_sentences']:,} "
        f"advice sentences. A final advice sentence occurs in "
        f"{data['closing_advice_readings']:,} readings. All three drawn cards were named "
        f"in {data['all_cards_named_readings']:,}. There are {data['unique_combinations']:,} "
        f"unordered draws, including {data['duplicate_combination_groups']:,} repeated "
        "combinations. The reproducibility package records data checksums."
    )
    artifacts = (
        "Inspect results/summary.json for the aggregate metrics and results/*.csv for "
        "sentence tags, draw IDs, phrase rules, similarity scores, grounding evidence, "
        f"per-reading ratios, and card-valence annotations. The default random seed is {data['seed']}."
    )
    embedding = summary["embeddings"]
    shared = {(row["scope"], row["shared_cards"]): row["mean"] for row in embedding["overlap"]}
    meaning = {row["role"]: row["delta"] for row in embedding["grounding"]}
    overlap_note = (
        "Frozen quantized MiniLM embeddings [10, 12] reproduce the same pattern. "
        f"From zero to two shared cards, cosine changes by "
        f"{number(shared['card', 2] - shared['card', 0])} in card sentences and "
        f"{number(shared['advice', 2] - shared['advice', 0])} in advice."
    )
    grounding_note = (
        f"The frozen MiniLM check [10, 12] shows a drawn-minus-control cosine gap of "
        f"{number(meaning['card'])} for card discussion and {number(meaning['advice'])} for advice."
    )
    with BytesIO() as buffer:
        with plt.rc_context({"pdf.fonttype": 42, "font.family": SANS}):
            with PdfPages(buffer, metadata={"Title": TITLE, "Author": AUTHORS,
                                            "Subject": "SI 671 Final Project Report"}) as pdf:
                draw_overview(pdf, abstract)
                draw_background(pdf, detail)
                draw_rq1(pdf, rq1)
                draw_rq2(pdf, structure, overlap_note)
                draw_rq3(pdf, structure, grounding_note)
                draw_rq4(pdf, rq4)
                draw_conclusion(pdf, summary)
                draw_references(pdf, 8, contributions or {}, RUN_COMMAND, artifacts)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(buffer.getbuffer())


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=root / "results" / "summary.json")
    parser.add_argument("--output", type=Path, default=root / "SI671_Final_Report.pdf")
    parser.add_argument(
        "--contributions", type=Path,
        help='Optional JSON with the author names as keys and individual contributions as values',
    )
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    contributions = {}
    if args.contributions:
        contributions = json.loads(args.contributions.read_text(encoding="utf-8"))
    build_report(summary, args.output, contributions)
    print(args.output)


if __name__ == "__main__":
    main()

