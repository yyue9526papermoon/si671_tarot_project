"""Analyze card overlap, clustering, and grounding in generated tarot readings."""

from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


TOKEN = re.compile(r"[a-z]+")
CARD_COLUMNS = ["card", "advice"]
SCOPES = ["whole", *CARD_COLUMNS]
SUITS = ("Major", "Cups", "Pentacles", "Swords", "Wands")
N_CONTROL_SETS = 32
N_PERMUTATIONS = 499
PAIRS_PER_STRATUM = 8000


def _card_labels(reference, names):
    return np.array([(reference[name]["suit"] or "Major").title() for name in names])


def _masker(names):
    aliases = set()
    for name in names:
        bare = name.lower().removeprefix("the ")
        aliases.update([bare, "the " + bare])
        if bare == "judgement":
            aliases.update(["judgment", "the judgment"])
    aliens = [
        "major arcana", "minor arcana", "arcana",
        "cups?", "pentacles?", "swords?", "wands?",
    ]
    terms = [re.escape(name) for name in sorted(aliases, key=lambda s: (-len(s), s))]
    return re.compile(r"\b(?:" + "|".join(terms + aliens) + r")\b", re.IGNORECASE)


def _role_texts(sentences, index, column):
    per_role = {}
    for role in CARD_COLUMNS:
        selected = sentences.loc[sentences.role == role]
        per_role[role] = selected.groupby("reading_id")[column].agg(" ".join)
    per_role["whole"] = sentences.groupby("reading_id")[column].agg(" ".join)
    return {role: per_role[role].reindex(index, fill_value="").tolist() for role in SCOPES}


def _representation(texts, seed):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), stop_words="english", max_features=16000,
        dtype=np.float32,
    )
    lexical = vectorizer.fit_transform(texts)
    dimensions = min(64, lexical.shape[0] - 1, lexical.shape[1] - 1)
    if dimensions < 2:
        return lexical, normalize(lexical.toarray())
    svd = TruncatedSVD(n_components=dimensions, n_iter=7, random_state=seed)
    return lexical, normalize(svd.fit_transform(lexical))


def _combination_buckets(cards, size):
    buckets = {}
    for row, values in enumerate(cards):
        for shared_cards in combinations(sorted(values), size):
            buckets.setdefault(shared_cards, []).append(row)
    return [np.asarray(rows, dtype=np.int32) for rows in buckets.values() if len(rows) >= 2]


def _sample_pairs(cards, rng):
    """Sample unique unordered reading pairs uniformly within overlap strata."""
    n = len(cards)
    n_by_card = sum(comb(count, 2) for count in Counter(cards.ravel()).values())
    buckets_two = _combination_buckets(cards, 2)
    buckets_three = _combination_buckets(cards, 3)
    n_by_two = sum(comb(len(bucket), 2) for bucket in buckets_two)
    n3 = sum(comb(len(bucket), 2) for bucket in buckets_three)
    n2 = n_by_two - 3 * n3
    n1 = n_by_card - 2 * n2 - 3 * n3
    totals = {0: comb(n, 2) - n1 - n2 - n3, 1: n1, 2: n2, 3: n3}
    goals = {shared: min(total, PAIRS_PER_STRATUM) for shared, total in totals.items()}
    pairs = {shared: set() for shared in totals}

    # For overlap two, each qualifying pair belongs to exactly one two-card
    # bucket. Choosing buckets proportional to size choose two makes it uniform.
    weights = np.array([comb(len(bucket), 2) for bucket in buckets_two], dtype=float)
    if goals[2]:
        weights /= weights.sum()
        while len(pairs[2]) < goals[2]:
            drawn_groups = rng.choice(len(buckets_two), size=1024, p=weights)
            for group in drawn_groups:
                first, second = sorted(rng.choice(buckets_two[group], size=2, replace=False))
                if tuple(sorted(cards[first])) != tuple(sorted(cards[second])):
                    pairs[2].add((first, second))
                    if len(pairs[2]) == goals[2]:
                        break

    for bucket in buckets_three:
        pairs[3].update(combinations(bucket, 2))
    if len(pairs[3]) > goals[3]:
        ordered = sorted(pairs[3])
        keep = rng.choice(len(ordered), size=goals[3], replace=False)
        pairs[3] = {ordered[i] for i in keep}

    if any(goals[shared] and goals[shared] == totals[shared] for shared in (0, 1)):
        # On small datasets enumerate strata that must be sampled exhaustively.
        for first in range(n):
            right = cards[first + 1:]
            overlaps = (cards[first, :, None] == right[:, None, :]).any(axis=2).sum(axis=1)
            for shared in (0, 1):
                if goals[shared] == totals[shared]:
                    pairs[shared].update((first, first + 1 + int(i))
                                         for i in np.flatnonzero(overlaps == shared))

    while any(len(pairs[shared]) < goals[shared] for shared in (0, 1)):
        drawn = np.sort(rng.integers(0, n, size=(16000, 2)), axis=1)
        left, right = drawn.T
        overlaps = (cards[left, :, None] == cards[right, None, :]).any(axis=2).sum(axis=1)
        for shared in (0, 1):
            for first, second in drawn[overlaps == shared]:
                if len(pairs[shared]) == goals[shared]:
                    break
                pairs[shared].add((first, second))
    records = [
        (shared, int(first), int(second))
        for shared in totals
        for first, second in sorted(pairs[shared])
    ]
    frame = pd.DataFrame(records, columns=["shared_cards", "reading_id_1", "reading_id_2"])
    return totals, frame


def _summaries(values):
    if len(values) == 0:
        return {"mean": None, "median": None, "q10": None, "q90": None}
    return {name: float(value) for name, value in zip(
        ("mean", "median", "q10", "q90"),
        (np.mean(values), *np.quantile(values, [.5, .1, .9])),
    )}


def _purity(labels, cluster, class_count, cluster_count):
    counts = np.bincount(cluster * class_count + labels,
                         minlength=class_count * cluster_count)
    return float(counts.reshape(cluster_count, class_count).max(axis=1).sum() / len(labels))


def _alignment(latent, truth, scope, seed, rng):
    observed = np.linalg.norm(latent, axis=1) > 0
    latent, truth = latent[observed], truth[observed]
    labels, class_names = pd.factorize(truth, sort=True)
    k = len(class_names)
    if k < 2 or len(labels) <= k:
        return {"scope": scope, "n_readings": len(labels), "status": "insufficient_labels"}
    cluster = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(latent)
    nmi = normalized_mutual_info_score(labels, cluster)
    purity = _purity(labels, cluster, k, k)
    nmi_null, purity_null = [], []
    for _ in range(N_PERMUTATIONS):
        permuted = rng.permutation(labels)
        nmi_null.append(normalized_mutual_info_score(permuted, cluster))
        purity_null.append(_purity(permuted, cluster, k, k))
    return {
        "scope": scope, "n_readings": len(labels), "k": k,
        "class_names": class_names.tolist(),
        "cluster_sizes": np.bincount(cluster, minlength=k).tolist(),
        "target": "first_drawn_card_suit_or_major",
        "nmi": float(nmi), "purity": purity,
        "adjusted_rand": float(adjusted_rand_score(labels, cluster)),
        "permutations": N_PERMUTATIONS,
        "nmi_null_mean": float(np.mean(nmi_null)),
        "nmi_null_q95": float(np.quantile(nmi_null, .95)),
        "nmi_permutation_p": float((1 + np.count_nonzero(np.asarray(nmi_null) >= nmi))
                                   / (N_PERMUTATIONS + 1)),
        "purity_null_mean": float(np.mean(purity_null)),
        "purity_null_q95": float(np.quantile(purity_null, .95)),
    }


def _overlap_results(texts, pair_frame, suits, seed, rng):
    summary, cluster_results = [], []
    first = pair_frame.reading_id_1.to_numpy()
    second = pair_frame.reading_id_2.to_numpy()
    overlap = pair_frame.shared_cards.to_numpy()
    for variant, scope_texts in texts.items():
        for scope, rows in scope_texts.items():
            lexical, latent = _representation(rows, seed)
            if variant == "masked":
                cluster_results.append(_alignment(latent, suits, scope, seed, rng))
            valid = (lexical.getnnz(axis=1)[first] > 0) & (lexical.getnnz(axis=1)[second] > 0)
            a, b = lexical[first], lexical[second]
            cosine = np.asarray(a.multiply(b).sum(axis=1)).ravel()
            intersection = a.multiply(b).getnnz(axis=1)
            union = a.getnnz(axis=1) + b.getnnz(axis=1) - intersection
            jaccard = np.divide(intersection, union, where=union > 0,
                                out=np.zeros(len(union), dtype=float))
            lsa = np.einsum("ij,ij->i", latent[first], latent[second])
            for metric, scores in [("tfidf_cosine", cosine),
                                   ("tfidf_term_jaccard", jaccard), ("lsa_cosine", lsa)]:
                pair_frame[f"{variant}_{scope}_{metric}"] = np.where(valid, scores, np.nan)
                for shared in sorted(set(overlap)):
                    values = scores[valid & (overlap == shared)]
                    summary.append({"variant": variant, "scope": scope, "metric": metric,
                                    "shared_cards": int(shared), "n_pairs": len(values),
                                    **_summaries(values)})
    return summary, cluster_results


def _keyword_tokens(keyword):
    return tuple(TOKEN.findall(keyword.lower()))


def _keyword_index(reference, names):
    index, lengths = {}, set()
    for card_id, name in enumerate(names):
        for keyword in reference[name]["keywords_upright"]:
            terms = _keyword_tokens(keyword)
            if terms and any(len(t) >= 4 and t not in ENGLISH_STOP_WORDS for t in terms):
                index.setdefault(terms, set()).add(card_id)
                lengths.add(len(terms))
    return index, sorted(lengths)


def _has_keyword(masked_text, reference, names):
    index, lengths = _keyword_index(reference, names)
    matched_cards = np.zeros((len(masked_text), len(names)), dtype=bool)
    for sentence, text in enumerate(masked_text):
        tokens = _keyword_tokens(text)
        for length in lengths:
            for start in range(len(tokens) - length + 1):
                matching = index.get(tokens[start:start + length])
                if matching:
                    matched_cards[sentence, list(matching)] = True
    return matched_cards


def _controls(cards, suits, rng):
    """Sample three distinct undrawn cards, preserving each position's suit."""
    n, positions = cards.shape
    control = np.empty((n, N_CONTROL_SETS, positions), dtype=np.int32)
    buckets = {suit: np.flatnonzero(suits == suit) for suit in np.unique(suits)}
    for reading, drawn in enumerate(cards):
        for suit in sorted(set(suits[drawn])):
            columns = np.flatnonzero(suits[drawn] == suit)
            pool = np.setdiff1d(buckets[suit], drawn, assume_unique=True)
            ranks = rng.random((N_CONTROL_SETS, len(pool)))
            picked = pool[np.argsort(ranks, axis=1)[:, :len(columns)]]
            control[reading][:, columns] = picked
    return control


def _drawn_and_control(scores, drawing, controls):
    rows = np.arange(len(drawing))
    best_drawn = scores[rows[:, None], drawing].max(axis=1)
    best_undrawn = scores[rows[:, None, None], controls].max(axis=2).mean(axis=1)
    return best_drawn, best_undrawn


def _evidence_summary(sentences, first_suit):
    rows = []
    for role in ["all", *CARD_COLUMNS]:
        selected = sentences if role == "all" else sentences.loc[sentences.role == role]
        for suit in ("all", *SUITS):
            frame = selected if suit == "all" else selected.loc[
                first_suit[selected.reading_id.to_numpy()] == suit]
            if not len(frame):
                continue
            rows.append({"role": role, "first_suit": suit, "n_sentences": len(frame),
                         "n_readings": int(frame.reading_id.nunique()),
                         **{column: float(frame[column].mean()) for column in (
                             "lexical_generic", "keyword_drawn", "keyword_control",
                             "tfidf_drawn", "tfidf_control", "tfidf_delta",
                             "lsa_drawn", "lsa_control", "lsa_delta",
                         )}})
    return rows


def _grounding(sentences, cards, reference, names, all_suits, masker, seed, rng):
    readings = sentences.reading_id.to_numpy()
    texts = sentences.strict_masked.tolist()
    ref_texts = [
        masker.sub(" ", " ".join(
            [ref["meaning_upright"], *ref["keywords_upright"]]))
        for ref in (reference[name] for name in names)
    ]
    # Fit the descriptive similarity representation without suit/reading labels.
    lexical, latent = _representation(ref_texts + texts, seed)
    size = len(names)
    controls = _controls(cards, all_suits, rng)[readings]
    drawn = cards[readings]
    exact = _has_keyword(texts, reference, names)
    evidence = sentences[["reading_id", "sentence_id", "role", "is_closing"]].copy()
    positive, baseline = _drawn_and_control(exact, drawn, controls)
    evidence["keyword_drawn"] = positive
    evidence["keyword_control"] = baseline
    evidence["lexical_generic"] = ~positive
    for name, scores in [
        ("tfidf", (lexical[size:] @ lexical[:size].T).toarray()),
        ("lsa", latent[size:] @ latent[:size].T),
    ]:
        positive, baseline = _drawn_and_control(scores, drawn, controls)
        evidence[f"{name}_drawn"] = positive
        evidence[f"{name}_control"] = baseline
        evidence[f"{name}_delta"] = positive - baseline
    return evidence


def _generic_by_reading(evidence, index, suits):
    ratio = evidence.groupby("reading_id").lexical_generic.agg(
        n_sentences="size", n_generic_sentences="sum", generic_ratio="mean")
    ratio = ratio.reindex(index)
    ratio.index.name = "reading_id"
    for column in ("n_sentences", "n_generic_sentences"):
        ratio[column] = ratio[column].fillna(0).astype(int)
    for role in CARD_COLUMNS:
        values = evidence.loc[evidence.role == role].groupby("reading_id").lexical_generic.mean()
        ratio[f"{role}_generic_ratio"] = values
    ratio["first_card_suit"] = suits[:, 0]
    ratio["contains_major"] = (suits == "Major").any(axis=1)
    summary = []
    for grouping in [None, "first_card_suit", "contains_major"]:
        groups = [("all", ratio)] if grouping is None else ratio.groupby(grouping)
        for value, frame in groups:
            subset = frame.generic_ratio.dropna()
            summary.append({
                "group_field": grouping or "all", "group": str(value),
                "n_readings": len(frame), "n_with_sentences": len(subset),
                "n_sentences": int(frame.n_sentences.sum()),
                "mean_card_generic_ratio": _mean_or_none(frame.card_generic_ratio),
                "mean_advice_generic_ratio": _mean_or_none(frame.advice_generic_ratio),
                **_summaries(subset.to_numpy()),
            })
    return ratio, summary


def _mean_or_none(values):
    return float(values.mean()) if values.notna().any() else None


def _suit_prediction(texts, target, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(target)), target, groups))
    rows = []
    for scope in SCOPES:
        features = np.asarray(texts[scope])
        predicted = target.copy()
        majority = target.copy()
        per_fold = []
        for fold, (train, test) in enumerate(folds):
            if set(groups[train]) & set(groups[test]):
                raise ValueError("Suit prediction group leakage")
            train_counts = Counter(target[train])
            common = min(train_counts, key=lambda label: (-train_counts[label], label))
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), stop_words="english", max_features=25000, min_df=2)
            x_train = vectorizer.fit_transform(features[train])
            model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            model.fit(x_train, target[train])
            predicted[test] = model.predict(vectorizer.transform(features[test]))
            majority[test] = common
            per_fold.append({
                "fold": fold, "n_test": len(test),
                "n_test_combinations": len(set(groups[test])),
                "majority_label": common,
                "accuracy": float(accuracy_score(target[test], predicted[test])),
                "majority_accuracy": float(accuracy_score(target[test], majority[test])),
            })
        rows.append({
            "scope": scope, "n_readings": len(target), "n_combinations": len(set(groups)),
            "target": "first_drawn_card_suit_or_major", "labels": list(SUITS),
            "accuracy": float(accuracy_score(target, predicted)),
            "majority_accuracy": float(accuracy_score(target, majority)),
            "macro_f1": float(f1_score(target, predicted, average="macro", labels=SUITS)),
            "majority_macro_f1": float(f1_score(target, majority, average="macro", labels=SUITS)),
            "confusion_matrix": confusion_matrix(target, predicted, labels=SUITS).tolist(),
            "folds": per_fold,
        })
    return rows


def analyze_structure(readings, sentences, reference, output, seed=671):
    """Run RQ2/RQ3 and write reproducible aggregate and observation tables."""
    output = Path(output)
    index = readings.reading_id.to_numpy()
    if not np.array_equal(index, np.arange(len(readings))):
        raise ValueError("Structure analysis requires sequential reading IDs")
    names = sorted(reference)
    card_index = {name: i for i, name in enumerate(names)}
    cards = np.asarray([[card_index[card] for card in row] for row in readings.cards])
    if cards.shape != (len(readings), 3) or any(len(set(row)) != 3 for row in cards):
        raise ValueError("Structure analysis requires three distinct cards per reading")
    all_suits = _card_labels(reference, names)
    suits = all_suits[cards]
    masker = _masker(names)
    sentences = sentences.sort_values(["reading_id", "sentence_id"]).copy()
    sentences["strict_masked"] = sentences.text.map(
        lambda text: " ".join(masker.sub(" ", text).split()))
    texts = {"full": _role_texts(sentences, index, "text"),
             "masked": _role_texts(sentences, index, "strict_masked")}
    rng = np.random.default_rng(seed)
    with threadpool_limits(limits=2):
        totals, pair_frame = _sample_pairs(cards, rng)
        overlap, clusters = _overlap_results(texts, pair_frame, suits[:, 0], seed, rng)
        evidence = _grounding(sentences, cards, reference, names, all_suits, masker, seed, rng)
        reading_ratios, generic = _generic_by_reading(evidence, index, suits)
        prediction = _suit_prediction(texts["masked"], suits[:, 0],
                                     readings.combination.to_numpy(), seed)
    pair_frame.to_csv(output / "pair_similarity.csv", index=False)
    evidence.to_csv(output / "sentence_grounding.csv", index=False)
    reading_ratios.to_csv(output / "reading_generic_ratios.csv")
    results = {
        "seed": seed,
        "rq2_overlap": {
            "pair_totals": totals,
            "sample_counts": {int(s): int(n) for s, n in pair_frame.shared_cards.value_counts().items()},
            "unique_readings_per_stratum": {
                int(s): len(set(group.reading_id_1) | set(group.reading_id_2))
                for s, group in pair_frame.groupby("shared_cards")
            },
            "metrics": overlap,
        },
        "rq2_cluster": clusters,
        "rq3_grounding": {
            "grounding_metrics": _evidence_summary(evidence, suits[:, 0]),
            "generic_ratio": generic,
            "suit_prediction": prediction,
        },
        "policy": {
            "pair_sample": "Uniform unique unordered reading pairs within each exact overlap, up to 8000 each. The same sampled pairs are reused across conditions. Shared readings mean pairs are statistically dependent.",
            "masked": "Case-insensitively remove all canonical card names, article variants, common suit words, and arcana labels, then normalize whitespace. Role labels come from original text.",
            "similarities": "L2-normalized English TF-IDF word unigrams/bigrams; Jaccard on its nonzero terms; L2-normalized 64-dimensional truncated SVD is a corpus-trained latent semantic check.",
            "cluster": "K-means on masked role-specific SVD. Labels are the first drawn card's suit or Major Arcana. Permutations shuffle these labels across readings and serve as a descriptive null.",
            "grounding": "Strictly masked sentences are compared to upright Tarotoo meanings and keyword phrases. Each control set draws three distinct undrawn cards, with the same suit as the drawn card in each position.",
            "control_sets_per_reading": N_CONTROL_SETS,
            "generic_ratio": "Fraction of sentences without an exact normalized content-keyword phrase from any drawn card. A lexical non-match can still be a valid paraphrase.",
            "prediction": "Five-fold stratified cross-validation grouped by unordered three-card combination. Training folds fit vocabulary and logistic model; each fold's training majority is the baseline.",
        },
    }
    (output / "structure.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return results

