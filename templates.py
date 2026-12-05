"""Mine recurring phrases and advice sentence templates from AI tarot readings."""

from collections import defaultdict
from math import comb

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer


PHRASE_MIN_SUPPORT = 0.02
RULE_MIN_SUPPORT = 0.002
LIFT_TOLERANCE = 0.5
JACCARD_THRESHOLD = 0.55
BANDS = 24
ROWS_PER_BAND = 4
MAX_TEMPLATES = 25
TOKEN_PATTERN = r"(?u)\b\w+(?:['’]\w+)?\b"


def mine_phrases(readings, sentences, output):
    """Use Apriori's downward closure for the restricted card -> phrase rules."""
    word_ngrams = CountVectorizer(
        ngram_range=(1, 3), token_pattern=TOKEN_PATTERN
    ).build_analyzer()

    def reading_ngrams(text):
        for sentence in text.splitlines():
            yield from word_ngrams(sentence)

    vectorizer = CountVectorizer(
        analyzer=reading_ngrams, binary=True, min_df=PHRASE_MIN_SUPPORT, dtype=np.int32
    )
    sentence_documents = sentences.groupby("reading_id")["masked"].agg("\n".join)
    documents = vectorizer.fit_transform(
        sentence_documents.reindex(readings["reading_id"], fill_value="")
    )
    phrases = vectorizer.get_feature_names_out()
    document_count = np.asarray(documents.sum(axis=0)).ravel()

    cards = sorted({card for draw in readings["cards"] for card in draw})
    card_index = {card: index for index, card in enumerate(cards)}
    card_rows = [
        (index, card_index[card])
        for index, draw in enumerate(readings["cards"])
        for card in set(draw)
    ]
    rows, columns = zip(*card_rows)
    present = csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, columns)),
        shape=(len(readings), len(cards)),
    )
    card_count = np.asarray(present.sum(axis=0)).ravel()
    joint = (present.T @ documents).toarray()
    n_readings = len(readings)
    support = document_count / n_readings
    joint_support = joint / n_readings
    confidence = joint / card_count[:, None]
    lift = confidence / support
    deviation = np.abs(lift - 1)

    phrase_table = pd.DataFrame(
        {
            "phrase": phrases,
            "ngram": [phrase.count(" ") + 1 for phrase in phrases],
            "document_count": document_count,
            "support": support,
            "mean_lift": lift.mean(axis=0),
            "min_lift": lift.min(axis=0),
            "max_lift": lift.max(axis=0),
            "mean_abs_lift_deviation": deviation.mean(axis=0),
            "fraction_cards_lift_near_1": (deviation <= LIFT_TOLERANCE).mean(axis=0),
            "generic": (deviation <= LIFT_TOLERANCE).all(axis=0),
        }
    ).sort_values(
        ["generic", "support", "mean_abs_lift_deviation", "phrase"],
        ascending=[False, False, True, True],
    )
    phrase_table.to_csv(output / "rq1_phrases.csv", index=False)
    rules = pd.DataFrame(
        {
            "card": np.repeat(cards, len(phrases)),
            "phrase": np.tile(phrases, len(cards)),
            "card_count": np.repeat(card_count, len(phrases)),
            "phrase_count": np.tile(document_count, len(cards)),
            "joint_count": joint.ravel(),
            "support": joint_support.ravel(),
            "confidence": confidence.ravel(),
            "lift": lift.ravel(),
            "frequent_pair": (joint_support >= RULE_MIN_SUPPORT).ravel(),
        }
    )
    rules.to_csv(output / "rq1_card_phrase_rules.csv", index=False)
    generic_phrases = phrase_table.loc[phrase_table["generic"]]
    generic_trigrams = generic_phrases.loc[generic_phrases["ngram"] == 3]
    readable_trigrams = generic_trigrams.loc[
        generic_trigrams["phrase"].map(
            lambda phrase: any(word not in ENGLISH_STOP_WORDS for word in phrase.split())
        )
    ]
    return {
        "phrase_min_support": PHRASE_MIN_SUPPORT,
        "rule_min_support": RULE_MIN_SUPPORT,
        "lift_tolerance": LIFT_TOLERANCE,
        "n_frequent_phrases": len(phrase_table),
        "n_generic_phrases": len(generic_phrases),
        "n_generic_trigrams": len(generic_trigrams),
        "n_frequent_card_phrase_rules": int(rules["frequent_pair"].sum()),
        "top_phrases": generic_phrases.head(10).to_dict("records"),
        "top_generic_trigrams": readable_trigrams.head(10).to_dict("records"),
    }


def group_shingles(advice):
    """Collapse identical shingle sets before similarity search."""
    analyzer = CountVectorizer(ngram_range=(3, 3), token_pattern=TOKEN_PATTERN).build_analyzer()
    shingle_ids = {}
    groups = defaultdict(list)
    for row, text in enumerate(advice["masked"]):
        ids = frozenset(
            shingle_ids.setdefault(shingle, len(shingle_ids)) for shingle in analyzer(text)
        )
        if ids:
            groups[ids].append(row)
    return list(groups), list(groups.values())


def minhash_neighbors(shingle_sets, members, seed):
    """Generate candidate pairs by band collision and verify their exact Jaccard."""
    rng = np.random.default_rng(seed)
    prime = 2_147_483_647
    signature_size = BANDS * ROWS_PER_BAND
    slopes = rng.integers(1, prime, size=signature_size, dtype=np.uint64)
    offsets = rng.integers(0, prime, size=signature_size, dtype=np.uint64)
    bands = [defaultdict(list) for _ in range(BANDS)]
    neighbors = [{index} for index in range(len(shingle_sets))]
    exact_pairs = sum(len(rows) * (len(rows) - 1) // 2 for rows in members)
    candidate_count = exact_pairs
    verified_count = exact_pairs

    for index, shingles in enumerate(shingle_sets):
        ids = np.fromiter(shingles, dtype=np.uint64)[:, None]
        signature = ((ids * slopes + offsets) % prime).min(axis=0)
        candidates = set()
        for values, band in zip(signature.reshape(BANDS, ROWS_PER_BAND), bands):
            bucket = band[values.tobytes()]
            candidates.update(bucket)
            bucket.append(index)

        for other_index in candidates:
            pair_count = len(members[index]) * len(members[other_index])
            candidate_count += pair_count
            other = shingle_sets[other_index]
            if min(len(shingles), len(other)) / max(len(shingles), len(other)) < JACCARD_THRESHOLD:
                continue
            intersection = len(shingles & other)
            union = len(shingles) + len(other) - intersection
            if intersection / union >= JACCARD_THRESHOLD:
                neighbors[index].add(other_index)
                neighbors[other_index].add(index)
                verified_count += pair_count
    return neighbors, candidate_count, verified_count, exact_pairs


def rank_templates(advice, neighbors, members):
    """Build representative-centered templates from directly verified edges."""
    reading_ids = advice["reading_id"].to_numpy()
    templates = []
    for index, near in enumerate(neighbors):
        rows = {row for neighbor in near for row in members[neighbor]}
        distinct_readings = len({reading_ids[row] for row in rows})
        if distinct_readings >= 2:
            templates.append((members[index][0], rows, distinct_readings))

    records = []
    covered = set()
    for rank in range(1, min(MAX_TEMPLATES, len(templates)) + 1):
        index, rows, distinct_readings = max(
            templates,
            key=lambda row: (len(row[1] - covered), len(row[1]), -row[0]),
        )
        new_rows = rows - covered
        if not new_rows:
            break
        covered.update(new_rows)
        representative = advice.iloc[index]
        records.append(
            {
                "rank": rank,
                "representative_text": representative["text"],
                "representative_masked": representative["masked"],
                "sentence_count": len(rows),
                "reading_count": distinct_readings,
                "new_sentences": len(new_rows),
                "cumulative_coverage": len(covered) / len(advice),
                "example_reading_id": int(representative["reading_id"]),
            }
        )
    columns = [
        "rank", "representative_text", "representative_masked", "sentence_count",
        "reading_count", "new_sentences", "cumulative_coverage", "example_reading_id",
    ]
    return pd.DataFrame(records, columns=columns)


def analyze_templates(readings, sentences, output, seed):
    """Return report statistics and write the RQ1 phrase and template tables."""
    phrase_summary = mine_phrases(readings, sentences, output)
    advice = sentences.loc[sentences["role"] == "advice"].reset_index(drop=True)
    shingle_sets, members = group_shingles(advice)
    neighbors, candidates, verified, exact_pairs = minhash_neighbors(shingle_sets, members, seed)
    templates = rank_templates(advice, neighbors, members)
    templates.to_csv(output / "rq1_templates.csv", index=False)
    top_ten = templates.head(10)
    n_shingled = sum(map(len, members))
    return {
        **phrase_summary,
        "n_advice_sentences": len(advice),
        "n_shingled_advice_sentences": n_shingled,
        "n_possible_shingled_pairs": comb(n_shingled, 2),
        "n_unique_advice_shingle_sets": len(shingle_sets),
        "n_lsh_candidates": candidates,
        "n_verified_pairs": verified,
        "n_exact_shingle_pairs": exact_pairs,
        "jaccard_threshold": JACCARD_THRESHOLD,
        "lsh_bands": BANDS,
        "lsh_rows_per_band": ROWS_PER_BAND,
        "top10_template_coverage": float(top_ten["cumulative_coverage"].max()) if len(top_ten) else 0.0,
        "top_templates": top_ten.to_dict("records"),
    }

