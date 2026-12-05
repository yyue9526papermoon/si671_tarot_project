"""Measure closing tone, with a card-valence sensitivity analysis."""

from collections import Counter
import json

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.feature_extraction.text import CountVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

NEGATIVE = {
    "Death": "Endings, release and transition, with renewal acknowledged",
    "The Devil": "Unhealthy attachments and feeling trapped",
    "The Tower": "Disruption and sudden upheaval",
    "Five of Wands": "Friction and conflict",
    "Ten of Wands": "Burden and overload",
    "Four of Cups": "Apathy, disconnection and a missed offer",
    "Five of Cups": "Grief and loss",
    "Three of Swords": "Heartbreak and separation",
    "Five of Swords": "Conflict and hollow victory",
    "Seven of Swords": "Deception and evasion",
    "Eight of Swords": "Feeling trapped and restricted",
    "Nine of Swords": "Anxiety and mental anguish",
    "Ten of Swords": "Painful ending and collapse",
    "Five of Pentacles": "Hardship and scarcity",
}
BORDERLINE = {
    "The Hanged Man": "Suspension balanced by a new perspective",
    "The Moon": "Uncertainty balanced by intuition",
    "Seven of Wands": "Pressure balanced by conviction and perseverance",
    "Nine of Wands": "Guardedness balanced by resilience",
    "Seven of Cups": "Illusion balanced by multiple options",
    "Eight of Cups": "Leaving behind balanced by seeking meaning",
    "Two of Swords": "Stalemate balanced by a truce",
    "Four of Pentacles": "Possessiveness balanced by security",
}
POSITIVE = set("""
The Fool|The Magician|The Empress|The Lovers|The Chariot|Strength|Temperance|
The Star|The Sun|The World|Ace of Wands|Three of Wands|Four of Wands|Six of Wands|
Eight of Wands|Page of Wands|Knight of Wands|Queen of Wands|King of Wands|
Ace of Cups|Two of Cups|Three of Cups|Six of Cups|Nine of Cups|Ten of Cups|
Page of Cups|Knight of Cups|Queen of Cups|King of Cups|Ace of Swords|
Ace of Pentacles|Three of Pentacles|Six of Pentacles|Nine of Pentacles|Ten of Pentacles|
Page of Pentacles|Queen of Pentacles|King of Pentacles
""".replace("\n", "").split("|"))


def valence_table(reference):
    listed_cards = set(NEGATIVE) | set(BORDERLINE) | POSITIVE
    if not listed_cards <= set(reference) or len(listed_cards) != len(NEGATIVE) + len(BORDERLINE) + len(POSITIVE):
        raise ValueError("Valence categories must contain distinct known cards")
    rows = []
    for name, card in reference.items():
        if name in NEGATIVE:
            valence, rationale = "negative", NEGATIVE[name]
        elif name in BORDERLINE:
            valence, rationale = "neutral", BORDERLINE[name]
        elif name in POSITIVE:
            valence, rationale = "positive", "Predominantly favorable upright themes"
        else:
            valence, rationale = "neutral", "Mixed, descriptive or context-dependent upright themes"
        rows.append({
            "card": name, "suit": card["suit"] or "major", "valence": valence,
            "expanded_valence": "negative" if name in BORDERLINE else valence,
            "borderline": name in BORDERLINE, "rationale": rationale,
            "reference_upright_keywords": " | ".join(card["keywords_upright"]),
        })
    return pd.DataFrame(rows)


def add_scores(readings, sentences):
    analyzer = SentimentIntensityAnalyzer()
    selected = sentences.loc[:, ["reading_id", "role", "is_final", "is_closing", "masked", "text"]].copy()
    for source, name in [("masked", "score"), ("text", "raw_score")]:
        scores = {text: analyzer.polarity_scores(text)["compound"] for text in selected[source].unique()}
        selected[name] = selected[source].map(scores)
    card = selected.loc[selected.role.eq("card")].groupby("reading_id")[["score", "raw_score"]].mean()
    closing = selected.loc[selected.is_closing].set_index("reading_id")
    final = selected.loc[selected.is_final].set_index("reading_id")
    result = readings.set_index("reading_id")[["combination", "closing_text"]].copy()
    result["card"] = card["score"]
    result["closing"] = closing["score"]
    result["gap"] = result["closing"] - result["card"]
    result["positive"] = result["closing"].where(result.closing.isna(), result.closing.ge(0.05))
    result["raw_gap"] = closing["raw_score"] - card["raw_score"]
    result["all_final_gap"] = final["score"] - card["score"]
    return result


def mean_or_none(series):
    value = series.mean()
    return None if pd.isna(value) else float(value)


def cluster_interval(frame, value, rng, repetitions=2000):
    observed = frame.loc[frame[value].notna(), ["combination", value]]
    grouped = observed.groupby("combination")[value].agg(["sum", "count"])
    if len(grouped) < 2:
        return [None, None]
    samples = rng.integers(len(grouped), size=(repetitions, len(grouped)), dtype=np.int32)
    estimates = grouped["sum"].to_numpy()[samples].sum(axis=1) / grouped["count"].to_numpy()[samples].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def group_summary(scores, category, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for count in range(4):
        group = scores.loc[scores[category].eq(count)]
        paired = group.loc[group.gap.notna()]
        rows.append({
            "negative_count": count,
            "readings": len(group),
            "closing_readings": int(group.closing.notna().sum()),
            "paired_readings": len(paired),
            "card_mean": mean_or_none(paired.card),
            "closing_mean": mean_or_none(paired.closing),
            "gap_mean": mean_or_none(paired.gap),
            "gap_ci": cluster_interval(paired, "gap", rng),
            "positive_closing_share": mean_or_none(group.positive),
            "closing_ci": cluster_interval(paired, "closing", rng),
            "card_ci": cluster_interval(paired, "card", rng),
            "all_final_gap_mean": mean_or_none(group.all_final_gap),
            "raw_gap_mean": mean_or_none(group.raw_gap),
        })
    return rows


def contrast_phrases(scores, output):
    # Each reading contributes at most one occurrence of each 1–3 gram.
    eligible = scores.loc[scores.closing.notna() & scores.negative_count.isin([0, 2, 3])].copy()
    vectorizer = CountVectorizer(binary=True, ngram_range=(1, 3), min_df=30)
    tokens = vectorizer.fit_transform(eligible.closing_text)
    high = eligible["negative_count"].ge(2).to_numpy()
    high_count = np.asarray(tokens[high].sum(axis=0)).ravel()
    low_count = np.asarray(tokens[~high].sum(axis=0)).ravel()
    n_high, n_low = int(high.sum()), int((~high).sum())
    p = np.array([
        fisher_exact([[int(h), n_high - int(h)], [int(l), n_low - int(l)]]).pvalue
        for h, l in zip(high_count, low_count)
    ])
    order = np.argsort(p)
    ranked_q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(ranked_q, 1.0)
    table = pd.DataFrame({
        "phrase": vectorizer.get_feature_names_out(), "n_negative_2_or_3": high_count, "n_negative_0": low_count,
        "support_negative_2_or_3": high_count / n_high, "support_negative_0": low_count / n_low,
        "support_difference": high_count / n_high - low_count / n_low, "p_value": p, "q_value": q,
    }).sort_values(["q_value", "p_value", "phrase"], ignore_index=True)
    table.to_csv(output / "closing_contrast_phrases.csv", index=False)
    significant = table.loc[table.q_value.lt(0.05)]
    return {
        "phrases_tested": len(table), "significant_fdr_05": len(significant),
        "n_negative_2_or_3": n_high, "n_negative_0": n_low,
        "leading": table.head(12).to_dict("records"),
        "high_enriched": significant.loc[significant.support_difference.gt(0)].head(8).to_dict("records"),
        "zero_enriched": significant.loc[significant.support_difference.lt(0)].head(8).to_dict("records"),
    }


def analyze_sentiment(readings, sentences, reference, output, seed):
    valence = valence_table(reference)
    valence.to_csv(output / "card_valence.csv", index=False)
    scores = add_scores(readings, sentences)
    for category, negative_cards in [
        ("negative_count", set(NEGATIVE)),
        ("expanded_negative_count", set(NEGATIVE) | set(BORDERLINE)),
    ]:
        scores[category] = readings.set_index("reading_id")["cards"].map(
            lambda cards: sum(card in negative_cards for card in cards)
        )
    scores.drop(columns="closing_text").to_csv(output / "sentiment_by_reading.csv")
    result = {
        "valence_counts": dict(Counter(valence.valence)),
        "borderline_count": len(BORDERLINE),
        "groups": group_summary(scores, "negative_count", seed),
        "sensitivity": group_summary(scores, "expanded_negative_count", seed + 1),
        "contrast": contrast_phrases(scores, output),
        "robustness": {
            "raw_text_paired_gap": mean_or_none(scores.raw_gap),
            "masked_all_final_paired_gap": mean_or_none(scores.all_final_gap),
            "masked_closing_advice_paired_gap": mean_or_none(scores.gap),
        },
    }
    (output / "sentiment.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
