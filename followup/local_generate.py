"""Generate 48 fixed-seed readings on localhost and score the one-card swap."""

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SECTIONS = ("card1", "card2", "card3", "overall")
N_ANCHORS = 12
BASE_SEED = 671
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_TOKENS = 260
MODEL = "Qwen3.5-2B"
MODEL_SHA = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
URL = "http://127.0.0.1:18931/v1/chat/completions"
PROMPT = (
    "Write a concise English tarot reading for these upright cards, in order: "
    "Card 1: {first}; Card 2: {second}; Card 3: {third}. "
    "Provide the four sections card1, card2, card3, and overall. "
    "Use one or two sentences per section, at most 30 words in each section."
)
SCHEMA = {
    "type": "object",
    "properties": {section: {"type": "string"} for section in SECTIONS},
    "required": list(SECTIONS),
    "additionalProperties": False,
}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def reference_names():
    return sorted(json.loads(line)["name"] for line in (
        PROJECT / "data" / "cards.jsonl"
    ).read_text(encoding="utf-8").splitlines() if line.strip())


def make_plan():
    rng = random.Random(BASE_SEED)
    names = reference_names()
    plan = []
    for anchor in range(1, N_ANCHORS + 1):
        first, second, original, replacement = rng.sample(names, 4)
        seeds = rng.sample(range(1, 2**31 - 1), 2)
        for condition, third in (("A", original), ("B", replacement)):
            for index, seed in enumerate(seeds, start=1):
                cards = [first, second, third]
                plan.append({
                    "anchor": anchor, "condition": condition, "seed_index": index, "seed": seed,
                    "cards": cards, "prompt": PROMPT.format(first=first, second=second, third=third),
                })
    return plan


def key(record):
    return record["anchor"], record["condition"], record["seed_index"]


def request_reading(opener, task):
    payload = {
        "model": "tarot-qwen",
        "messages": [{"role": "user", "content": task["prompt"]}],
        "seed": task["seed"], "temperature": TEMPERATURE, "top_p": TOP_P,
        "max_tokens": MAX_TOKENS, "stream": False,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "tarot_reading", "strict": True, "schema": SCHEMA,
        }},
    }
    request = Request(URL, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with opener.open(request, timeout=120) as response:
        result = json.load(response)
    answer = result["choices"][0]
    raw = answer["message"]["content"]
    sections = json.loads(raw)
    if answer["finish_reason"] != "stop" or set(sections) != set(SECTIONS) or not all(
        isinstance(value, str) and value.strip() for value in sections.values()
    ):
        raise ValueError(f"Incomplete generation for {key(task)} (finish={answer['finish_reason']})")
    return {
        **task, "sections": sections, "raw": raw, "seconds": time.monotonic() - started,
        "finish_reason": answer["finish_reason"], "completion_tokens": result["usage"]["completion_tokens"],
    }


def generate(plan, output):
    raw_file = output / "rq4_readings.jsonl"
    records = {}
    expected = {key(task): task for task in plan}
    if raw_file.is_file():
        for line in raw_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            identity = key(row)
            if identity in records or identity not in expected or any(
                row[field] != value for field, value in expected[identity].items()
            ):
                raise ValueError(f"Existing raw data does not match the fixed experiment: {identity}")
            records[identity] = row
    opener = build_opener(ProxyHandler({}))
    with raw_file.open("a", encoding="utf-8") as handle:
        for task in plan:
            identity = key(task)
            if identity in records:
                continue
            row = request_reading(opener, task)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            records[identity] = row
            print(f"RQ4 {len(records)}/{len(plan)} ({identity}), {row['seconds']:.1f}s", flush=True)
    return [records[key(task)] for task in plan]


def score(readings, design, output):
    sys.path.insert(0, str(PROJECT))
    import numpy as np
    from embeddings import encode, model_files
    from structure import _masker

    base_sections = (*SECTIONS, "whole")
    masker = _masker(reference_names())
    texts = []
    for reading in readings:
        parts = [reading["sections"][section] for section in SECTIONS]
        for text in (*parts, " ".join(parts)):
            texts.append(" ".join(masker.sub(" ", text).split()))
    if any(not text for text in texts):
        raise ValueError("A generation section is empty after masking")
    vectors = encode(texts, model_files(PROJECT / "data" / "minilm", download=False))
    vectors = vectors.reshape(len(readings), len(base_sections), -1)
    by_key = {key(row): (row, vector) for row, vector in zip(readings, vectors)}
    results = []
    for anchor in range(1, N_ANCHORS + 1):
        a1, x1 = by_key[(anchor, "A", 1)]
        _, x2 = by_key[(anchor, "A", 2)]
        b1, y1 = by_key[(anchor, "B", 1)]
        _, y2 = by_key[(anchor, "B", 2)]
        if a1["cards"][:2] != b1["cards"][:2] or a1["cards"][2] == b1["cards"][2]:
            raise ValueError(f"Expected an isolated third-card swap for anchor {anchor}")

        def cosine(left, right):
            return np.clip(np.einsum("ij,ij->i", left, right), -1, 1)

        same = (cosine(x1, x2) + cosine(y1, y2)) / 2
        swap = (cosine(x1, y2) + cosine(x2, y1)) / 2
        for section, s, w in zip(
            (*base_sections, "unchanged"), (*same, same[:2].mean()), (*swap, swap[:2].mean())
        ):
            results.append({
                "anchor": anchor, "section": section, "card1": a1["cards"][0], "card2": a1["cards"][1],
                "original_card3": a1["cards"][2], "replacement_card3": b1["cards"][2],
                "same": float(s), "swap": float(w), "gap": float(s - w),
            })
    with (output / "rq4_anchor_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    rng = np.random.default_rng(BASE_SEED + 4)
    bootstrap = rng.integers(N_ANCHORS, size=(10000, N_ANCHORS))
    flips = 2 * ((np.arange(2 ** N_ANCHORS)[:, None] >> np.arange(N_ANCHORS)) & 1) - 1
    rows = []
    for section in ("unchanged", "card1", "card2", "card3", "overall", "whole"):
        group = [row for row in results if row["section"] == section]
        gaps = np.array([row["gap"] for row in group], dtype=np.float64)
        rows.append({
            "section": section, "n_anchors": len(group),
            "same_mean": float(np.mean([row["same"] for row in group])),
            "swap_mean": float(np.mean([row["swap"] for row in group])),
            "gap_mean": float(gaps.mean()), "gap_median": float(np.median(gaps)),
            "bootstrap_95": np.quantile(gaps[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(),
            "positive_anchors": int(np.count_nonzero(gaps > 0)),
            "sign_flip_p_two_sided": float(np.mean(np.abs((flips @ gaps) / len(gaps)) >= abs(gaps.mean()) - 1e-12)),
        })
    write_json(output / "rq4.json", {
        "design": {**design, "accepted_readings": len(readings)},
        "primary_section": "unchanged", "sections": rows,
        "elapsed_seconds": sum(row["seconds"] for row in readings),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--score-only", action="store_true", help="Score the saved 48 readings without serving a model")
    parser.add_argument("--generate-only", action="store_true", help="Save generated text and defer scoring")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan = make_plan()
    design = {
        "n_anchors": N_ANCHORS, "requested_readings": len(plan), "model": MODEL,
        "quantization": "Q4_K_M GGUF", "runtime": "llama.cpp 1.1.1-dev b12977 CPU x86-64",
        "seed": BASE_SEED, "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS,
        "prompt": PROMPT, "model_sha256": MODEL_SHA, "reasoning": "off",
        "plan": plan,
        "comparison": "Mean within-condition different-seed cosine minus mean cross-condition different-seed cosine",
        "uncertainty": "10,000 anchor bootstrap draws and two-sided exact anchor-level sign flip; secondary sections exploratory",
    }
    manifest = output / "rq4_manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != design:
        raise ValueError("Existing manifest differs from the fixed generation plan")
    write_json(manifest, design)
    if args.score_only:
        readings = [json.loads(line) for line in (output / "rq4_readings.jsonl").read_text(encoding="utf-8").splitlines()]
        if [{field: row[field] for field in task} for task, row in zip(plan, readings, strict=True)] != plan:
            raise ValueError("The saved generation rows do not match the fixed plan")
    else:
        readings = generate(plan, output)
    if args.generate_only:
        print(f"Saved {len(readings)} generation records", flush=True)
        return
    score(readings, design, output)
    print(output / "rq4.json", flush=True)


if __name__ == "__main__":
    main()
