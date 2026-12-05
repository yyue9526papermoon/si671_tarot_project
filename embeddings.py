"""Repeat the overlap and grounding comparisons with frozen MiniLM embeddings."""

import hashlib
import json
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.preprocessing import normalize
from tokenizers import Tokenizer

from structure import (
    N_CONTROL_SETS, _card_labels, _controls, _drawn_and_control, _masker,
)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def model_files(directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    for remote, expected in MODEL_FILES.items():
        path = directory / remote.rsplit("/", 1)[-1]
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"{path} is missing. Run with --download.")
            temporary = path.with_suffix(path.suffix + ".partial")
            urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{remote}", temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected model file hash: {remote}")
            temporary.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected model file hash: {path}")
    return directory


def encode(texts, directory):
    """Embed unique nonempty texts, pooling token vectors without padding."""
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.inter_op_num_threads = 1
    # Byte loading also works on Windows when the project path contains non-ASCII characters.
    session = ort.InferenceSession(
        (directory / "model_quint8_avx2.onnx").read_bytes(),
        sess_options=options, providers=["CPUExecutionProvider"],
    )
    inputs = {
        "input_ids": "ids",
        "attention_mask": "attention_mask",
        "token_type_ids": "type_ids",
    }
    input_names = [item.name for item in session.get_inputs()]
    unique = sorted({text for text in texts if text.strip()}, key=lambda text: (len(text), text))
    locations = {text: i for i, text in enumerate(unique)}
    vectors = np.zeros((len(unique) + 1, 384), dtype=np.float32)
    for start in range(0, len(unique), 64):
        batch = tokenizer.encode_batch(unique[start:start + 64])
        feed = {
            name: np.array([getattr(encoding, inputs[name]) for encoding in batch], dtype=np.int64)
            for name in input_names
        }
        hidden = session.run(["last_hidden_state"], feed)[0]
        mask = feed["attention_mask"].astype(np.float32)
        pooled = np.einsum("bth,bt->bh", hidden, mask) / mask.sum(axis=1, keepdims=True)
        vectors[start:start + len(pooled)] = normalize(pooled)
    return vectors[[locations.get(text, len(unique)) for text in texts]]


def pair_results(readings, sentences, vectors, pairs):
    ids = sentences.reading_id.to_numpy()
    first = pairs.reading_id_1.to_numpy()
    second = pairs.reading_id_2.to_numpy()
    summary = []
    for scope in ("whole", "card", "advice"):
        selected = np.ones(len(ids), dtype=bool) if scope == "whole" else sentences.role.eq(scope).to_numpy()
        docs = np.zeros((len(readings), vectors.shape[1]), dtype=np.float32)
        np.add.at(docs, ids[selected], vectors[selected])
        docs = normalize(docs)
        present = np.any(docs != 0, axis=1)
        pair_good = present[first] & present[second]
        similarity = np.einsum("ij,ij->i", docs[first], docs[second])
        pairs[scope] = np.where(pair_good, similarity, np.nan)
        for shared, group in pairs.groupby("shared_cards"):
            valid = group[scope].dropna()
            summary.append({
                "scope": scope, "shared_cards": int(shared), "n_pairs": len(valid),
                "mean": float(valid.mean()) if len(valid) else None,
            })
    return summary


def grounding_results(readings, sentences, vectors, meaning_vectors, reference, names, seed, output):
    name_id = {name: i for i, name in enumerate(names)}
    cards = np.array([[name_id[card] for card in row] for row in readings.cards])
    suits = _card_labels(reference, names)
    ids = sentences.reading_id.to_numpy()
    controls = _controls(cards, suits, np.random.default_rng(seed + 151))[ids]
    drawn, control = _drawn_and_control(vectors @ meaning_vectors.T, cards[ids], controls)
    evidence = sentences.loc[:, ["reading_id", "sentence_id", "role"]].assign(drawn=drawn, control=control)
    evidence["delta"] = evidence.drawn - evidence.control
    evidence = evidence.loc[np.any(vectors != 0, axis=1)]
    evidence.to_csv(output / "minilm_sentence_grounding.csv", index=False)
    groups = [("all", evidence), *evidence.groupby("role")]
    return [{
        "role": role, "n_sentences": len(group), "drawn_mean": float(group.drawn.mean()),
        "control_mean": float(group.control.mean()), "delta": float(group.delta.mean()),
    } for role, group in groups if len(group)]


def analyze_embeddings(readings, sentences, reference, output, seed, model_dir, download):
    pair_path = output / "pair_similarity.csv"
    if not pair_path.is_file():
        raise FileNotFoundError(f"{pair_path} is missing. Run the structure section first.")
    pairs = pd.read_csv(pair_path, usecols=["reading_id_1", "reading_id_2", "shared_cards"])
    if pairs[["reading_id_1", "reading_id_2"]].max().max() >= len(readings):
        raise ValueError("Saved pair indices do not belong to this corpus")
    names = sorted(reference)
    masker = _masker(names)
    # Mirror the lexical comparisons, including removal of standalone suit names.
    texts = [masker.sub(" ", text).strip() for text in sentences.masked]
    meanings = [masker.sub(" ", reference[name]["meaning_upright"]).strip() for name in names]
    encoded = encode(texts + meanings, model_files(model_dir, download))
    vectors = encoded[:len(texts)]
    result = {
        "model": MODEL, "revision": REVISION, "format": "ONNX AVX2 uint8",
        "file_sha256": MODEL_FILES, "control_sets_per_draw": N_CONTROL_SETS,
        "overlap": pair_results(readings, sentences, vectors, pairs),
        "grounding": grounding_results(
            readings, sentences, vectors, encoded[len(texts):], reference, names, seed, output
        ),
    }
    pairs.to_csv(output / "minilm_pair_similarity.csv", index=False)
    (output / "minilm.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
