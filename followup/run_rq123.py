"""Run held-out template mining, shared-card tests, and targeted deletion."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "3")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))

from embeddings import MODEL, REVISION, encode, model_files
from run_experiments import SOURCES, get_data, prepare
from structure import _masker

DEFAULT_SEED = 671
HELDOUT_SHARE = 0.30
MAX_PAIRS_PER_STRATUM = 4000
PERMUTATION_REPEATS = 999
RANDOM_DELETION_REPEATS = 5
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?", re.IGNORECASE)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_corpus():
    readings, sentences, reference = prepare(get_data(PROJECT / "data"))
    masker = _masker(reference)
    sentences["masked"] = sentences["text"].map(
        lambda text: " ".join(masker.sub(" | ", text).split())
    )
    readings["sentences"] = sentences.groupby("reading_id")["masked"].agg(tuple)
    readings["masked_text"] = readings["sentences"].map("\n".join)
    return readings, reference


def split_corpus(readings, seed, output):
    splitter = GroupShuffleSplit(n_splits=1, test_size=HELDOUT_SHARE, random_state=seed)
    train_index, test_index = next(splitter.split(readings, groups=readings.combination))
    discovery = readings.iloc[np.sort(train_index)].reset_index(drop=True)
    heldout = readings.iloc[np.sort(test_index)].reset_index(drop=True)
    if set(discovery.combination) & set(heldout.combination):
        raise ValueError("The grouped split placed a card combination in both sets")
    manifest = readings.loc[:, ["reading_id", "combination"]].copy()
    manifest["split"] = "discovery"
    manifest.iloc[test_index, manifest.columns.get_loc("split")] = "heldout"
    manifest.to_csv(output / "split_manifest.csv", index=False)
    return discovery, heldout


def lexical_terms(text):
    """Use unigrams/bigrams without forming n-grams across hidden spans."""
    for part in re.split(r"[|\n]", text):
        words = [
            word.lower() for word in WORD.findall(part)
            if len(word) > 1 and word.lower() not in ENGLISH_STOP_WORDS
        ]
        yield from words
        yield from (" ".join(pair) for pair in zip(words, words[1:]))


def remove_marked_spans(text, words, removed):
    """Leave the untouched text in place and mark each contiguous deletion."""
    if not removed.any():
        return text
    firsts = np.flatnonzero(removed & ~np.r_[False, removed[:-1]])
    lasts = np.flatnonzero(removed & ~np.r_[removed[1:], False])
    output, cursor = [], 0
    for first, last in zip(firsts, lasts):
        output.extend((text[cursor:words[first].start()], " | "))
        cursor = words[last].end()
    output.append(text[cursor:])
    return "".join(output)


def mark_phrases(words, phrases, lengths):
    """Resolve overlapping phrase hits left-to-right, taking the longest first."""
    marked = np.zeros(len(words), dtype=bool)
    hits = []
    cursor = 0
    while cursor < len(words):
        found = next(
            (length for length in lengths if cursor + length <= len(words) and words[cursor:cursor + length] in phrases),
            0,
        )
        if found:
            marked[cursor:cursor + found] = True
            hits.append(" ".join(words[cursor:cursor + found]))
            cursor += found
        else:
            cursor += 1
    return marked, hits


def deletion_views(sentences, phrases, lengths, rng):
    """Match the amount of deletion in each sentence span in every control."""
    n_variants = RANDOM_DELETION_REPEATS + 1
    documents = [[] for _ in range(n_variants)]
    count_before, count_removed = 0, 0
    hits = []
    for sentence in sentences:
        modified_sentence = [[] for _ in range(n_variants)]
        for span in sentence.split("|"):
            matches = list(WORD.finditer(span))
            words = tuple(match[0].lower() for match in matches)
            marked, labels = mark_phrases(words, phrases, lengths)
            count_before += len(words)
            count_removed += int(marked.sum())
            hits.extend(labels)
            modified_sentence[0].append(remove_marked_spans(span, matches, marked))
            for replicate in range(1, n_variants):
                shifted = np.roll(marked, rng.integers(len(words))) if marked.any() else marked
                modified_sentence[replicate].append(remove_marked_spans(span, matches, shifted))
        for document, segments in zip(documents, modified_sentence):
            document.append("|".join(segments))
    return ["\n".join(document) for document in documents], count_before, count_removed, hits


def prepare_views(heldout, phrase_list, seed, output):
    phrases = {tuple(word.lower() for word in WORD.findall(phrase)) for phrase in phrase_list}
    if not phrases or any(len(phrase) < 2 for phrase in phrases):
        raise ValueError("RQ3 needs a nonempty frozen inventory of multiword phrases")
    lengths = sorted({len(phrase) for phrase in phrases}, reverse=True)
    variants = {"masked": heldout.masked_text.tolist(), "templates_removed": []}
    variants.update({f"matched_random_{i + 1}": [] for i in range(RANDOM_DELETION_REPEATS)})
    rng = np.random.default_rng(seed)
    records = []
    for reading in heldout.itertuples(index=False):
        texts, before, removed, hits = deletion_views(reading.sentences, phrases, lengths, rng)
        for variant, text in zip(list(variants)[1:], texts):
            if len(WORD.findall(text)) != before - removed:
                raise ValueError(f"Number of matched deleted words differs in {variant}")
            variants[variant].append(text)
        records.append({
            "reading_id": reading.reading_id, "words_before": before, "words_removed": removed,
            "template_hits": json.dumps(hits, ensure_ascii=False),
            "masked": reading.masked_text, "templates_removed": texts[0],
        })
    pd.DataFrame(records).to_csv(output / "rq3_deletions.csv", index=False)
    return variants, records


def select_pairs(readings, card_names, rng):
    card_index = {name: index for index, name in enumerate(card_names)}
    incidence = np.zeros((len(readings), len(card_names)), dtype=np.float32)
    for index, cards in enumerate(readings.cards):
        incidence[index, [card_index[card] for card in cards]] = 1
    left, right = np.triu_indices(len(readings), k=1)
    overlap = (incidence @ incidence.T)[left, right].astype(np.int8)
    all_counts = {str(k): int(np.count_nonzero(overlap == k)) for k in range(4)}
    pair_count = min(MAX_PAIRS_PER_STRATUM, *(all_counts[str(k)] for k in range(3)))
    if pair_count == 0:
        raise ValueError("At least one of the overlap strata 0, 1, 2 has no eligible pairs")
    selected = np.concatenate([
        rng.choice(np.flatnonzero(overlap == shared), size=pair_count, replace=False)
        for shared in range(3)
    ])
    left, right, overlap = left[selected], right[selected], overlap[selected]
    ids = readings.reading_id.to_numpy()
    frame = pd.DataFrame({"reading_id_1": ids[left], "reading_id_2": ids[right], "shared_cards": overlap})
    return frame, left, right, overlap, all_counts


def summarize_similarity(matrix, left, right, overlap, permutations):
    scores = matrix[left, right]
    means = {str(k): float(scores[overlap == k].mean()) for k in range(3)}
    gap = means["2"] - means["0"]
    null_parts = []
    zero, two = overlap == 0, overlap == 2
    for start in range(0, len(permutations), 50):
        rows = permutations[start:start + 50]
        null_parts.append(
            matrix[rows[:, left[two]], rows[:, right[two]]].mean(axis=1)
            - matrix[rows[:, left[zero]], rows[:, right[zero]]].mean(axis=1)
        )
    null = np.concatenate(null_parts)
    return {
        "mean_by_overlap": means, "gap_2_minus_0": gap,
        "permutation": {
            "repeats": len(null),
            "null_mean": float(null.mean()),
            "null_95": np.quantile(null, [0.025, 0.975]).tolist(),
            "p_one_sided": float((1 + np.count_nonzero(null >= gap)) / (len(null) + 1)),
        },
    }


def analyze_matrices(vectors, metric, frame, left, right, overlap, permutations):
    metrics, observed_gaps = [], {}
    for variant, vector in vectors.items():
        matrix = vector @ vector.T
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        np.clip(matrix, -1, 1, out=matrix)
        if variant.startswith("matched_random_"):
            observed = matrix[left, right]
            observed_gaps[variant] = float(observed[overlap == 2].mean() - observed[overlap == 0].mean())
            if variant == "matched_random_1":
                random_sum = matrix.copy()
            else:
                random_sum += matrix
            continue
        metrics.append({
            "metric": metric, "variant": variant,
            **summarize_similarity(matrix, left, right, overlap, permutations),
        })
        frame[f"{metric}_{variant}"] = matrix[left, right]
    random_mean = random_sum / RANDOM_DELETION_REPEATS
    metrics.append({
        "metric": metric, "variant": "matched_random",
        **summarize_similarity(random_mean, left, right, overlap, permutations),
    })
    frame[f"{metric}_matched_random"] = random_mean[left, right]
    masked, removed, random = [row["gap_2_minus_0"] for row in metrics]
    contrast = {
        "metric": metric,
        "removed_minus_masked": removed - masked,
        "random_minus_masked": random - masked,
        "removed_minus_random": removed - random,
        "random_replicate_gaps": list(observed_gaps.values()),
    }
    return metrics, contrast


def run_rq23(discovery, heldout, reference, output, seed):
    inventory = pd.read_csv(output / "rq1_frozen_phrases.csv", keep_default_na=False)
    phrases = inventory["phrase"].drop_duplicates().tolist()
    variants, deletion_records = prepare_views(heldout, phrases, seed + 12, output)
    vectorizer = TfidfVectorizer(analyzer=lexical_terms, max_features=20000, dtype=np.float32)
    vectorizer.fit(discovery.masked_text.tolist())
    lexical = {variant: vectorizer.transform(docs) for variant, docs in variants.items()}
    eligible = np.logical_and.reduce([vector.getnnz(axis=1) > 0 for vector in lexical.values()])
    if not eligible.any():
        raise ValueError("No held-out readings have usable vectors in every version")
    paired_readings = heldout.loc[eligible]
    rng = np.random.default_rng(seed + 23)
    frame, left, right, overlap, all_counts = select_pairs(paired_readings, list(reference), rng)
    permutations = np.vstack([rng.permutation(len(paired_readings)) for _ in range(PERMUTATION_REPEATS)])
    lexical = {variant: vector[eligible] for variant, vector in lexical.items()}
    with threadpool_limits(limits=3):
        metrics, contrast = analyze_matrices(lexical, "tfidf", frame, left, right, overlap, permutations)

    print(f"RQ2/RQ3: scoring MiniLM on {len(paired_readings)} readings in {len(variants)} views", flush=True)
    size = len(paired_readings)
    joined = [
        " ".join(document.replace("|", " ").split())
        for docs in variants.values() for document, use in zip(docs, eligible) if use
    ]
    encoded = encode(joined, model_files(PROJECT / "data" / "minilm", download=False))
    semantic = {
        variant: encoded[index * size:(index + 1) * size]
        for index, variant in enumerate(variants)
    }
    with threadpool_limits(limits=3):
        minilm_metrics, minilm_contrast = analyze_matrices(
            semantic, "minilm", frame, left, right, overlap, permutations
        )
    frame.to_csv(output / "rq23_pair_scores.csv", index=False)
    result = {
        "seed": seed,
        "data": {
            "n_total": len(discovery) + len(heldout),
            "n_discovery": len(discovery),
            "n_heldout": len(heldout),
            "n_eligible": len(paired_readings),
            "test_combo_count": int(heldout.combination.nunique()),
            "n_pairs_by_shared_card": {str(k): int((overlap == k).sum()) for k in range(3)},
            "n_available_pairs_by_shared_card": all_counts,
            "source_sha256": {name: value[1] for name, value in SOURCES.items()},
        },
        "primary_metric": "minilm",
        "metrics": minilm_metrics + metrics,
        "ablation": {
            "frozen_phrases": phrases,
            "random_repeats": RANDOM_DELETION_REPEATS,
            "readings_affected": sum(row["words_removed"] > 0 for row in deletion_records),
            "words_before": sum(row["words_before"] for row in deletion_records),
            "words_removed": sum(row["words_removed"] for row in deletion_records),
            "contrasts": [minilm_contrast, contrast],
        },
        "settings": {
            "split": "70/30 grouped by unordered three-card combination; vocabulary fit on discovery",
            "sampling": "balanced uniform sample of unique held-out pairs with 0, 1 or 2 shared cards",
            "masking": "full deck names, aliases, and standalone suit/Arcana words; mark hidden spans",
            "null": "reassign complete reading representations to slots in the same fixed pair graph",
            "deletion": "leftmost longest match in each contiguous span; independent circular shift of "
                        "the same deletion mask inside each original sentence/name-bounded span",
            "eligibility": "both endpoints have a nonempty frozen-vocabulary vector in every view",
            "minilm": {"model": MODEL, "revision": REVISION, "max_wordpieces": 256},
        },
    }
    write_json(output / "rq23.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", default="all", choices=("all", "rq1", "rq23"))
    parser.add_argument("--output", default=ROOT / "results", type=Path)
    parser.add_argument("--seed", default=DEFAULT_SEED, type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    readings, reference = load_corpus()
    discovery, heldout = split_corpus(readings, args.seed, output)
    print(f"Prepared {len(readings)} readings: {len(discovery)} discovery, {len(heldout)} held out.", flush=True)
    if args.section in ("all", "rq1"):
        from rq1 import analyze_rq1
        print("RQ1: discovering phrases and scoring reuse on held-out readings", flush=True)
        write_json(output / "rq1.json", analyze_rq1(discovery, heldout, output, args.seed))
    if args.section in ("all", "rq23"):
        print("RQ2/RQ3: scoring fixed held-out pairs", flush=True)
        run_rq23(discovery, heldout, reference, output, args.seed)
    print(output, flush=True)


if __name__ == "__main__":
    main()
