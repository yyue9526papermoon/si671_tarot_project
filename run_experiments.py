"""Prepare the Dendory corpus, run the four SI 671 analyses and save artifacts."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

# Keep memory and runtime predictable when fitting several lexical models.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 671
SOURCES = {
    "tarot_readings.csv": (
        "https://huggingface.co/datasets/Dendory/tarot/resolve/"
        "808ebe96510987e3a5d561ebeb91c87bab6da7a8/tarot_readings.csv",
        "a9c12e7a601dcba7f1d5dc216e10ca2206ea0bd8b4e0d3adcf0ccbd5a254bb6b",
    ),
    "cards.jsonl": (
        "https://huggingface.co/datasets/Tarotoo/tarotoo-tarot-card-meanings/resolve/"
        "5ff680274f980405a0373403045cae3e3f56d8e9/cards.jsonl",
        "42308076c8c474e1d37a1ce8a2cded6be956d11d4e16f3b124060b19d6138e89",
    ),
}
CARD_COLUMNS = ["Card 1", "Card 2", "Card 3"]
SPLIT_SENTENCE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
ABBREVIATIONS = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|etc|e\.g|i\.e)\.", re.I)
AMBIGUOUS = {"Death", "Justice", "Judgement", "Strength", "Temperance"}


def get_data(directory, download=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = directory / name
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"{path} is missing. Run with --download.")
            temporary = path.with_suffix(path.suffix + ".partial")
            urlretrieve(url, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Downloaded input differs from pinned revision: {name}")
            temporary.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input differs from pinned revision: {name}")
    return directory


def load_reference(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reference = {record["name"]: record for record in records}
    if len(reference) != 78 or len(records) != 78:
        raise ValueError("Expected 78 unique cards")
    return reference


def aliases(name):
    if name == "Wheel of Fortune":
        return ["The Wheel of Fortune", "Wheel of Fortune"]
    if name == "Judgement":
        return ["Judgement", "Judgment"]
    return [name]


def card_patterns(reference):
    """Use a broad mask and a narrower rule for ambiguous mention labels."""
    patterns = {}
    for name in reference:
        variants = [re.escape(alias) for alias in aliases(name)]
        alternatives = "|".join(variants)
        broad = rf"\b(?:the\s+card\s+of\s+|the\s+)?(?:{alternatives})(?:\s+card\b|\b)"
        mask = re.compile(broad, re.I)
        if name in AMBIGUOUS:
            explicit = (
                rf"(?i:\b(?:the\s+card\s+of\s+|the\s+)(?:{alternatives})\b"
                rf"|\b(?:{alternatives})\s+card\b)"
                rf"|\b(?:{alternatives})\b"
            )
        else:
            bare_major = name.removeprefix("The ")
            # A bare Major Arcana name is a likely mention if followed by "card".
            explicit = (
                rf"(?i:{broad})"
                rf"|(?i:\b{re.escape(bare_major)}\s+card\b)"
            )
            mask = re.compile(explicit)
        patterns[name] = (re.compile(explicit), mask)
    return patterns


def prepare(data):
    reference = load_reference(data / "cards.jsonl")
    source = pd.read_csv(data / "tarot_readings.csv", skipinitialspace=True, keep_default_na=False)
    if list(source) != CARD_COLUMNS + ["Reading"] or source.empty:
        raise ValueError("Unexpected corpus schema")
    lookup = {alias.casefold(): name for name in reference for alias in aliases(name)}
    raw_cards = source[CARD_COLUMNS].apply(lambda column: column.str.strip().str.casefold().map(lookup))
    if raw_cards.isna().any().any() or raw_cards.nunique(axis=1).ne(3).any():
        raise ValueError("Every reading needs three distinct known cards")
    patterns = card_patterns(reference)
    mask = re.compile("|".join(f"(?:{pattern.pattern})" for _, pattern in patterns.values()), re.I)
    reading_rows = []
    sentence_rows = []
    for reading_id, (card_row, reading) in enumerate(zip(raw_cards.itertuples(index=False, name=None), source.Reading)):
        normalized = unicodedata.normalize("NFKC", reading.replace("’", "'").strip())
        protected = ABBREVIATIONS.sub(lambda match: match[0].replace(".", "\x1e"), normalized)
        texts = [text.replace("\x1e", ".").strip() for text in SPLIT_SENTENCE.split(protected) if text.strip()]
        if not texts:
            raise ValueError(f"Reading {reading_id} has no text")
        sections = {"card": [], "advice": []}
        named = set()
        masked_sentences = []
        closing = ""
        for ordinal, text in enumerate(texts):
            mentioned = tuple(card for card in card_row if patterns[card][0].search(text))
            named.update(mentioned)
            role = "card" if mentioned else "advice"
            masked = re.sub(r"\s+", " ", mask.sub(" ", text)).strip()
            if mask.search(masked):
                raise ValueError(f"Card masking incomplete in reading {reading_id}")
            is_final = ordinal == len(texts) - 1
            is_closing = is_final and role == "advice"
            if is_closing:
                closing = masked
            sentence_rows.append({
                "reading_id": reading_id, "sentence_id": ordinal, "role": role,
                "text": text, "masked": masked, "named_cards": mentioned,
                "is_closing": is_closing, "is_final": is_final,
            })
            sections[role].append(masked)
            masked_sentences.append(masked)
        reading_rows.append({
            "reading_id": reading_id, "cards": card_row,
            "combination": " | ".join(sorted(card_row)), "all_cards_named": len(named) == 3,
            "card_text": " ".join(sections["card"]), "advice_text": " ".join(sections["advice"]),
            "closing_text": closing, "masked_text": " ".join(masked_sentences),
        })
    return pd.DataFrame(reading_rows), pd.DataFrame(sentence_rows), reference


def save_annotations(readings, sentences, output):
    export = sentences.copy()
    export["named_cards"] = export["named_cards"].map(" | ".join)
    export.to_csv(output / "labeled_sentences.csv", index=False)
    pd.DataFrame(readings["cards"].tolist(), columns=CARD_COLUMNS, index=readings["reading_id"]).assign(
        combination=readings["combination"],
        all_cards_named=readings["all_cards_named"],
    ).to_csv(output / "draws.csv", index_label="reading_id")


def corpus_summary(readings, sentences, reference, seed):
    combinations = Counter(readings["combination"])
    return {
        "readings": len(readings),
        "sentences": len(sentences),
        "card_sentences": int(sentences.role.eq("card").sum()),
        "advice_sentences": int(sentences.role.eq("advice").sum()),
        "closing_advice_readings": int(sentences.is_closing.sum()),
        "unique_combinations": len(combinations),
        "duplicate_combination_groups": sum(count > 1 for count in combinations.values()),
        "same_combination_pairs": sum(count * (count - 1) // 2 for count in combinations.values()),
        "cards": len(reference),
        "all_cards_named_readings": int(readings.all_cards_named.sum()),
        "seed": seed,
        "source_sha256": {name: digest for name, (_, digest) in SOURCES.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned data files")
    parser.add_argument("--sections", nargs="+", choices=("rq1", "structure", "rq4", "embeddings"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    readings, sentences, reference = prepare(get_data(args.data, args.download))
    args.output.mkdir(parents=True, exist_ok=True)
    save_annotations(readings, sentences, args.output)
    summary = {"data": corpus_summary(readings, sentences, reference, args.seed)}
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "vaderSentiment", "datasketch", "networkx")
    summary["software"] = {package: importlib.metadata.version(package) for package in packages}
    sections = args.sections or ["rq1", "structure", "rq4", "embeddings"]
    if "rq1" in sections:
        from templates import analyze_templates
        print("RQ1: phrases and recurring templates", flush=True)
        summary["rq1"] = analyze_templates(readings, sentences, args.output, args.seed)
    if "structure" in sections:
        from structure import analyze_structure
        print("RQ2 and RQ3: card overlap, clusters, grounding and prediction", flush=True)
        summary["rq2_rq3"] = analyze_structure(readings, sentences, reference, args.output, args.seed)
    if "rq4" in sections:
        from sentiment import analyze_sentiment
        print("RQ4: closing sentiment and contrast phrases", flush=True)
        summary["rq4"] = analyze_sentiment(readings, sentences, reference, args.output, args.seed)
    if "embeddings" in sections:
        from embeddings import analyze_embeddings
        print("RQ2 and RQ3: sentence-embedding sensitivity", flush=True)
        summary["embeddings"] = analyze_embeddings(
            readings, sentences, reference, args.output, args.seed, args.data / "minilm", args.download
        )
        for package in ("onnxruntime", "tokenizers"):
            summary["software"][package] = importlib.metadata.version(package)
    out_name = "summary.json" if args.sections is None else "summary_" + "_".join(sections) + ".json"
    summary_path = args.output / out_name
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
