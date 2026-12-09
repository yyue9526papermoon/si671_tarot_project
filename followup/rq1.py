"""Discover cross-draw stock phrases and verify sentence reuse on held-out readings."""

from collections import defaultdict
import math
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, triu
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS


WORD = re.compile(r"[a-z]+(?:'[a-z]+)?", re.IGNORECASE)
MIN_SUPPORT = 0.02
MAX_FROZEN_PHRASES = 20
MAX_REPRESENTATIVES = 25
JACCARD_THRESHOLD = 0.55
BLOCK_SIZE = 192


def word_spans(text):
    for part in re.split(r"[|\n]", text.lower()):
        yield WORD.findall(part)


def phrase_items(text):
    for words in word_spans(text):
        for length in (2, 3, 4):
            for start in range(len(words) - length + 1):
                phrase = words[start:start + length]
                if any(word not in ENGLISH_STOP_WORDS for word in phrase):
                    yield " ".join(phrase)


def draw_bits(frame, card_index):
    bits = np.zeros((len(frame), 2), dtype=np.uint64)
    for row, cards in enumerate(frame.cards):
        for card in cards:
            index = card_index[card]
            bits[row, index // 64] |= np.left_shift(np.uint64(1), np.uint64(index % 64))
    return bits


def no_overlap(bits, left, right):
    return np.all((bits[left] & bits[right]) == 0, axis=-1)


def find_witness(bits, positions):
    for index, first in enumerate(positions[:-1]):
        later = positions[index + 1:]
        possible = np.flatnonzero(no_overlap(bits, first, later))
        if possible.size:
            return int(first), int(later[possible[0]])
    return None


def is_subphrase(first, second):
    return any(
        f" {phrase} " in f" {container} "
        for phrase, container in ((first, second), (second, first))
    )


def analyze_phrases(discovery, heldout, discovery_bits, heldout_bits, output):
    vectorizer = CountVectorizer(analyzer=phrase_items, binary=True, min_df=MIN_SUPPORT, dtype=np.int32)
    training = vectorizer.fit_transform(discovery.masked_text)
    test = vectorizer.transform(heldout.masked_text)
    names = vectorizer.get_feature_names_out()
    train_count = training.getnnz(axis=0)
    test_count = test.getnnz(axis=0)
    training_columns = training.tocsc()
    test_columns = test.tocsc()
    n_discovery, n_heldout = len(discovery), len(heldout)
    discovery_ids = discovery.reading_id.to_numpy()

    all_left, all_right = np.triu_indices(n_heldout, k=1)
    disjoint = no_overlap(heldout_bits, all_left, all_right)
    left, right = all_left[disjoint], all_right[disjoint]
    n_disjoint = len(left)
    rows, frozen = [], []
    for column in np.lexsort((names, -train_count)):
        start, end = training_columns.indptr[column:column + 2]
        witness = find_witness(discovery_bits, training_columns.indices[start:end])
        row = {
            "phrase": str(names[column]),
            "discovery_count": int(train_count[column]),
            "discovery_support": float(train_count[column] / n_discovery),
            "heldout_count": int(test_count[column]),
            "heldout_support": float(test_count[column] / n_heldout),
            "discovery_witness_1": None if witness is None else int(discovery_ids[witness[0]]),
            "discovery_witness_2": None if witness is None else int(discovery_ids[witness[1]]),
        }
        rows.append(row)
        if witness is not None and len(frozen) < MAX_FROZEN_PHRASES and not any(
            is_subphrase(row["phrase"], existing["phrase"]) for existing in frozen
        ):
            contains = np.zeros(n_heldout, dtype=bool)
            start, end = test_columns.indptr[column:column + 2]
            contains[test_columns.indices[start:end]] = True
            pair_count = int(np.count_nonzero(contains[left] & contains[right]))
            frozen.append({
                **row,
                "heldout_disjoint_pair_count": pair_count,
                "heldout_disjoint_pair_support": pair_count / n_disjoint if n_disjoint else None,
            })
    if not frozen:
        raise ValueError("No frequent phrase recurred in two disjoint discovery draws")
    pd.DataFrame(rows).to_csv(output / "rq1_frequent_phrases.csv", index=False)
    pd.DataFrame(frozen).to_csv(output / "rq1_frozen_phrases.csv", index=False)

    # The frequent singletons have already passed downward-closure pruning.
    minimum_count = math.ceil(n_discovery * MIN_SUPPORT)
    joint = triu(training.T @ training, k=1, format="coo")
    itemsets = []
    for first, second, count in zip(joint.row, joint.col, joint.data):
        if count < minimum_count or is_subphrase(names[first], names[second]):
            continue
        joint_test = test_columns[:, first].multiply(test_columns[:, second]).getnnz()
        itemsets.append({
            "phrase1": str(names[first]), "phrase2": str(names[second]),
            "discovery_count": int(count), "discovery_support": float(count / n_discovery),
            "heldout_count": int(joint_test), "heldout_support": float(joint_test / n_heldout),
            "discovery_lift": float(count * n_discovery / (train_count[first] * train_count[second])),
        })
    itemsets.sort(key=lambda row: (-row["discovery_count"], row["phrase1"], row["phrase2"]))
    pd.DataFrame(itemsets, columns=[
        "phrase1", "phrase2", "discovery_count", "discovery_support",
        "heldout_count", "heldout_support", "discovery_lift",
    ]).to_csv(output / "rq1_phrase_itemsets.csv", index=False)
    return {
        "n_discovery": n_discovery,
        "n_heldout": n_heldout,
        "min_support": MIN_SUPPORT,
        "n_frequent_phrases": len(names),
        "n_frequent_itemsets": len(itemsets),
        "top_phrases": frozen[:10],
        "top_itemsets": itemsets[:10],
        "heldout_disjoint_pairs": n_disjoint,
        "n_frozen_phrases": len(frozen),
        "phrase_policy": (
            "Count document-level 2–4 word items containing a non-stopword. "
            "Freeze at most 20 by discovery support, each witnessed in two zero-overlap "
            "discovery draws. Keep the higher-ranked of nested phrases. All reported "
            "held-out disjoint pair counts use the entire held-out pair space."
        ),
    }


def sentence_shingles(frame, vocabulary):
    rows, columns, metadata = [], [], []
    for index, reading in enumerate(frame.itertuples(index=False)):
        for ordinal, sentence in enumerate(reading.sentences, start=1):
            shingles = {
                " ".join(words[start:start + 3])
                for words in word_spans(sentence)
                for start in range(len(words) - 2)
            }
            if not shingles:
                continue
            row = len(metadata)
            metadata.append((index, int(reading.reading_id), ordinal, sentence))
            rows.extend([row] * len(shingles))
            columns.extend(vocabulary.setdefault(phrase, len(vocabulary)) for phrase in sorted(shingles))
    return rows, columns, metadata


def shingle_matrix(indexes, width):
    rows, columns, metadata = indexes
    return csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, columns)),
        shape=(len(metadata), width),
    )


def exact_matches(left, right, left_bits, right_bits, upper_only=False):
    left_counts = left.getnnz(axis=1)
    right_counts = right.getnnz(axis=1)
    transpose = right.T.tocsc()
    for start in range(0, left.shape[0], BLOCK_SIZE):
        intersections = (left[start:start + BLOCK_SIZE] @ transpose).tocoo()
        rows = intersections.row + start
        columns = intersections.col
        union = left_counts[rows] + right_counts[columns] - intersections.data
        # Jaccard >= .55 exactly, avoiding boundary errors in float comparisons.
        eligible = 20 * intersections.data >= 11 * union
        if upper_only:
            eligible &= rows < columns
        eligible &= np.all((left_bits[rows] & right_bits[columns]) == 0, axis=1)
        yield rows[eligible], columns[eligible], intersections.data[eligible] / union[eligible]


def choose_representatives(training, bits):
    candidates = list(exact_matches(training, training, bits, bits, upper_only=True))
    rows = np.concatenate([chunk[0] for chunk in candidates])
    columns = np.concatenate([chunk[1] for chunk in candidates])
    graph = csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, columns)), shape=(len(bits), len(bits)))
    graph = graph + graph.T
    degrees = graph.getnnz(axis=1)
    covered = np.zeros(len(bits), dtype=bool)
    chosen = []
    for _ in range(MAX_REPRESENTATIVES):
        gain = graph @ (~covered).astype(np.int32) + ~covered
        gain[covered | (degrees == 0)] = 0
        best = int(gain.argmax())
        if gain[best] < 2:
            break
        chosen.append((best, int(degrees[best]), int(gain[best])))
        covered[best] = True
        covered[graph.indices[graph.indptr[best]:graph.indptr[best + 1]]] = True
    return chosen, len(rows)


def analyze_templates(discovery, heldout, discovery_bits, heldout_bits, output):
    vocabulary = {}
    train_indexes = sentence_shingles(discovery, vocabulary)
    test_indexes = sentence_shingles(heldout, vocabulary)
    training = shingle_matrix(train_indexes, len(vocabulary))
    test = shingle_matrix(test_indexes, len(vocabulary))
    train_metadata, test_metadata = train_indexes[2], test_indexes[2]
    train_bits = discovery_bits[[entry[0] for entry in train_metadata]]
    test_bits = heldout_bits[[entry[0] for entry in test_metadata]]
    chosen, n_discovery_pairs = choose_representatives(training, train_bits)

    best = {}
    representative_indexes = [row for row, _, _ in chosen]
    if chosen:
        for rows, columns, scores in exact_matches(test, training[representative_indexes], test_bits, train_bits[representative_indexes]):
            for row, column, score in zip(rows.tolist(), columns.tolist(), scores.tolist()):
                previous = best.get(row)
                if previous is None or (-score, column) < (-previous[1], previous[0]):
                    best[row] = column, score

    matched = []
    match_counts = defaultdict(int)
    for row, (column, score) in sorted(best.items()):
        _, reading_id, ordinal, sentence = test_metadata[row]
        match_counts[column] += 1
        matched.append({
            "reading_id": reading_id, "sentence_number": ordinal, "masked_sentence": sentence,
            "representative_id": column + 1, "jaccard": score,
        })
    templates = []
    for i, (row, degree, gain) in enumerate(chosen):
        _, reading_id, ordinal, sentence = train_metadata[row]
        templates.append({
            "representative_id": i + 1, "text": sentence,
            "discovery_reading_id": reading_id, "discovery_sentence_number": ordinal,
            "discovery_matches": degree, "discovery_marginal_coverage": gain,
            "heldout_matches": match_counts[i],
        })

    pd.DataFrame(templates, columns=[
        "representative_id", "text", "discovery_reading_id", "discovery_sentence_number",
        "discovery_matches", "discovery_marginal_coverage", "heldout_matches",
    ]).to_csv(output / "rq1_sentence_templates.csv", index=False)
    pd.DataFrame(matched, columns=[
        "reading_id", "sentence_number", "masked_sentence", "representative_id", "jaccard",
    ]).to_csv(output / "rq1_heldout_template_matches.csv", index=False)
    total_sentences = int(heldout.sentences.map(len).sum())
    n_matched_readings = len({row["reading_id"] for row in matched})
    return {
        "jaccard_threshold": JACCARD_THRESHOLD,
        "n_representatives": len(templates),
        "n_discovery_cross_draw_pairs": n_discovery_pairs,
        "n_heldout_sentences": total_sentences,
        "n_eligible_heldout_sentences": len(test_metadata),
        "n_heldout_matched_sentences": len(matched),
        "n_heldout_matched_readings": n_matched_readings,
        "heldout_sentence_coverage": len(matched) / total_sentences if total_sentences else None,
        "heldout_reading_coverage": n_matched_readings / len(heldout),
        "top_representatives": sorted(templates, key=lambda row: (-row["heldout_matches"], row["representative_id"]))[:6],
        "policy": (
            "Exact contiguous three-word shingle Jaccard. Select up to 25 nonredundant "
            "discovery exemplars by marginal discovery coverage. A discovery neighbor or "
            "held-out match must share zero cards with the exemplar. Count each held-out "
            "sentence at most once, assigned to its best eligible exemplar."
        ),
    }


def analyze_rq1(discovery, heldout, output, seed):
    """Return RQ1 summary, writing the fixed phrase inventory needed for RQ3."""
    card_names = sorted({card for frame in (discovery, heldout) for draw in frame.cards for card in draw})
    if len(card_names) > 128:
        raise ValueError("Packed card sets support at most 128 distinct cards")
    card_index = {name: index for index, name in enumerate(card_names)}
    discovery_bits = draw_bits(discovery, card_index)
    heldout_bits = draw_bits(heldout, card_index)
    report = analyze_phrases(discovery, heldout, discovery_bits, heldout_bits, output)
    report["templates"] = analyze_templates(discovery, heldout, discovery_bits, heldout_bits, output)
    return report
