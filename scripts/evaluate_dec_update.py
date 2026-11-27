"""Freeze ensemble and correction choices on validation, then score each split."""

import argparse
from collections import Counter
from itertools import combinations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from nslcot.io import ROOT, digest, file_hash, load_json, read_jsonl, save_json
from nslcot.metrics import classification_metrics, paired_scene_bootstrap
from nslcot.prediction import loaded
from nslcot.rules import verify


DEST = ROOT / "results/dec_update"
PILOT = ROOT / "data/processed"
CACHE = ROOT / "results/inference"
DIAGNOSTIC = ROOT / "results/final_demo"
DEPTHS = {"GRU1": "gru_1", "GRU3": "latent_gru", "GRU5": "gru_5"}
BASELINE = "GRU3"
GATES = {"advisory": None, "automatic": 1.0, "low_confidence": 0.70}


def feature_matrix(rows, cache):
    vectors = np.stack([np.load(cache / f"{r['id']}.npy", allow_pickle=False) for r in rows])
    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite features in {cache}")
    return vectors.astype(np.float32, copy=False)


def probabilities(rows, cache, training):
    features = feature_matrix(rows, cache)
    family = {}
    with torch.inference_mode():
        for name, key in {**DEPTHS, "Feedforward": "feedforward"}.items():
            members = []
            for fit in training["selected"][key]["fits"]:
                model, checkpoint = loaded(str(ROOT / fit["checkpoint"]))
                mean = np.asarray(checkpoint["mean"], dtype=np.float32)
                std = np.asarray(checkpoint["std"], dtype=np.float32)
                members.append(model(torch.from_numpy((features - mean) / std)).softmax(-1).numpy())
            if len(members) != 3:
                raise ValueError(f"Expected three checkpoints for {name}")
            family[name] = np.mean(members, axis=0)
    blends = [
        names for size in (2, 3) for names in combinations(DEPTHS, size)
    ]
    return {**family, **{"+".join(names): np.mean([family[n] for n in names], axis=0) for names in blends}}


def linear_models(train_rows, train_labels):
    features = feature_matrix(train_rows, CACHE / "features")
    mean, std = features.mean(0), features.std(0).clip(min=1e-4)
    x = (features - mean) / std
    y = [train_labels[r["id"]] for r in train_rows]
    models = {}
    for c in (0.001, 0.01, 0.1, 1.0):
        model = LogisticRegression(C=c, max_iter=2000, random_state=572).fit(x, y)
        models[f"Linear C={c:g}"] = model
    return mean, std, models


def add_linear(outputs, rows, cache, linear, name=None):
    mean, std, models = linear
    features = (feature_matrix(rows, cache) - mean) / std
    for key, model in models.items():
        if name is None or key == name:
            outputs[key] = model.predict_proba(features)


def apply_policy(rows, probability, facts, gate):
    neural = probability.argmax(axis=1).tolist()
    traces = [
        verify(row["question"], pred, facts.get(row["frame_id"], {}))
        for row, pred in zip(rows, neural, strict=True)
    ]
    final = [
        trace["final"] if gate is not None and conf <= gate else pred
        for trace, pred, conf in zip(traces, neural, probability.max(axis=1), strict=True)
    ]
    return neural, final, traces


def evaluate(rows, labels, outputs, fact_sources):
    y = [labels[r["id"]] for r in rows]
    scores, details = {}, {}
    for name, probability in outputs.items():
        neural = probability.argmax(axis=1).tolist()
        scores[name] = {"advisory": classification_metrics(y, neural)}
        details[name] = {"p_yes": probability[:, 1].tolist(), "advisory": neural}
        for source, facts in fact_sources.items():
            for mode in ("automatic", "low_confidence"):
                _, final, traces = apply_policy(rows, probability, facts, GATES[mode])
                key = f"{source}/{mode}"
                scores[name][key] = {
                    **classification_metrics(y, final),
                    "covered": sum(bool(t["checks"]) for t in traces),
                    "beneficial": sum(a != t and b == t for a, b, t in zip(neural, final, y)),
                    "harmful": sum(a == t and b != t for a, b, t in zip(neural, final, y)),
                }
                details[name][key] = final
    return scores, details


def save_scores(name, rows, labels, outputs, facts, selection):
    scores, details = evaluate(rows, labels, outputs, facts)
    y = [labels[r["id"]] for r in rows]
    baseline = details[BASELINE]["advisory"]
    chosen = selection["neural"]
    chosen_policy = selection["pilot_policy"]
    planned = dict.fromkeys([
        (chosen, "advisory"), (chosen_policy["model"], chosen_policy["mode"]),
        ("GRU1", "advisory"), ("GRU5", "advisory"), ("GRU1+GRU5", "advisory"),
        ("GRU1+GRU3", "advisory"),
        ("GRU5", "pilot/automatic"), ("GRU1+GRU5", "pilot/automatic"),
    ])
    paired = {}
    for model, mode in planned:
        if mode in details[model]:
            pred = details[model][mode]
            paired[f"{model}/{mode}"] = {
                "accuracy_delta": scores[model][mode]["accuracy"] - scores[BASELINE]["advisory"]["accuracy"],
                **paired_scene_bootstrap(rows, y, baseline, pred, iterations=10000),
            }
    rule_delta = {}
    for source in facts:
        for model in (BASELINE, "GRU5", "GRU1+GRU5"):
            before = details[model]["advisory"]
            for mode in ("automatic", "low_confidence"):
                key = f"{source}/{mode}"
                rule_delta[f"{model}/{key}"] = paired_scene_bootstrap(
                    rows, y, before, details[model][key], iterations=10000)
    result = {
        "questions": len(rows),
        "scenes": len({r["scene_id"] for r in rows}),
        "labels": dict(Counter(y)),
        "metrics": scores,
        "paired_vs_current_primary": paired,
        "paired_rule_change": rule_delta,
    }
    save_json(DEST / f"{name}_metrics.json", result)
    save_json(DEST / f"{name}_predictions.json",
              {"ids": [r["id"] for r in rows], "reference": y, "predictions": details})
    print(f"\n{name}: {len(rows)} questions, {result['scenes']} scenes")
    for model, metrics in scores.items():
        print(model, " ".join(f"{key}={m['accuracy']:.1%} (F1 {m['macro_f1']:.1%})"
                              for key, m in metrics.items()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Also score the frozen, newly featurized holdout.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = load_json(PILOT / "manifest.json")
    labels = load_json(PILOT / "labels.json")
    training = load_json(ROOT / "results/training/selection.json")
    current_policy = load_json(ROOT / "results/ensemble/selection.json")
    if current_policy["selected"] != "latent_gru" or training["inputs"]["manifest_sha256"] != digest(rows):
        raise ValueError("This comparison expects the recorded pilot and its three-step GRU ensemble")
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    pilot_facts = {r["frame_id"]: r["facts"] for r in read_jsonl(CACHE / "facts.jsonl")}
    if not all(r["frame_id"] in pilot_facts for r in rows):
        raise ValueError("Pilot fact cache is incomplete")
    linear = linear_models(train, labels)
    val_out = probabilities(val, CACHE / "features", training)
    add_linear(val_out, val, CACHE / "features", linear)
    val_scores, _ = evaluate(val, labels, val_out, {"pilot": pilot_facts})
    best_linear = max(linear[2], key=lambda name: val_scores[name]["advisory"]["macro_f1"])
    contenders = [BASELINE, "GRU1", "GRU5", "GRU1+GRU3", "GRU1+GRU5", "GRU3+GRU5",
                  "GRU1+GRU3+GRU5", "Feedforward", best_linear]
    neural = max(contenders, key=lambda name: val_scores[name]["advisory"]["macro_f1"])
    modes = ["advisory", "pilot/low_confidence", "pilot/automatic"]
    policy_model, mode = max(((name, mode) for mode in modes for name in contenders),
                             key=lambda item: val_scores[item[0]][item[1]]["macro_f1"])
    selection = {
        "selection_rule": "Highest original validation macro-F1; ties prefer advisory and current primary.",
        "promotion_rule": "Promote the frozen neural choice only if fresh accuracy improves with a positive lower bound of the paired scene-bootstrap 95% interval and macro-F1 does not fall.",
        "neural": neural,
        "pilot_policy": {"model": policy_model, "mode": mode},
        "best_linear": best_linear,
        "validation": val_scores,
        "checkpoint_manifest_sha256": digest(training),
        "pilot_manifest_sha256": digest(rows),
    }
    lock = DEST / "selection.json"
    if lock.exists() and load_json(lock) != selection:
        raise ValueError("Validation choice differs from the frozen selection")
    save_json(lock, selection)
    print("Frozen validation selection:", neural, policy_model, mode, flush=True)
    test = [r for r in rows if r["split"] == "test"]
    pilot_outputs = probabilities(test, CACHE / "features", training)
    add_linear(pilot_outputs, test, CACHE / "features", linear, best_linear)
    saved = {r["id"]: r["prediction"] for r in load_json(ROOT / "results/ensemble/metrics.json")["predictions"]}
    if pilot_outputs[BASELINE].argmax(axis=1).tolist() != [saved[r["id"]] for r in test]:
        raise ValueError("Recomputed baseline differs from the released demo")
    save_scores("pilot", test, labels, pilot_outputs, {"pilot": pilot_facts}, selection)

    diag = load_json(DIAGNOSTIC / "manifest.json")
    if {r["scene_id"] for r in diag} & {r["scene_id"] for r in rows}:
        raise ValueError("Diagnostic/pilot scene overlap")
    diag_rows = read_jsonl(DIAGNOSTIC / "outputs.jsonl")
    if {r["id"] for r in diag} != {r["id"] for r in diag_rows}:
        raise ValueError("Diagnostic fact cache is incomplete")
    by_id = {r["id"]: r for r in diag_rows}
    facts = {
        source: {r["frame_id"]: by_id[r["id"]][key] for r in diag}
        for source, key in (("full_context", "original_facts"), ("local_detail", "facts"))
    }
    diag_outputs = probabilities(diag, DIAGNOSTIC / "features", training)
    add_linear(diag_outputs, diag, DIAGNOSTIC / "features", linear, best_linear)
    save_scores("diagnostic", diag, load_json(DIAGNOSTIC / "labels.json"), diag_outputs, facts, selection)

    if args.fresh:
        fresh = DEST / "fresh"
        fresh_rows = load_json(fresh / "manifest.json")
        fresh_labels = load_json(fresh / "labels.json")
        protocol = load_json(fresh / "protocol.json")
        if {r["scene_id"] for r in fresh_rows} & {r["scene_id"] for r in rows + diag}:
            raise ValueError("Fresh holdout scene overlap")
        if (digest(fresh_rows) != protocol["manifest_sha256"]
                or digest(fresh_labels) != protocol["labels_sha256"]
                or file_hash(lock) != protocol["validation_selection_sha256"]
                or digest(fresh_rows) != load_json(fresh / "feature_protocol.json")["manifest_sha256"]):
            raise ValueError("Fresh holdout files differ from the frozen protocol")
        fresh_outputs = probabilities(fresh_rows, fresh / "features", training)
        add_linear(fresh_outputs, fresh_rows, fresh / "features", linear, best_linear)
        fresh_facts = {r["frame_id"]: r["facts"] for r in read_jsonl(fresh / "facts.jsonl")}
        sources = {"pilot": fresh_facts} if set(fresh_facts) == {r["frame_id"] for r in fresh_rows} else {}
        result = save_scores("fresh", fresh_rows, fresh_labels, fresh_outputs, sources, selection)
        lower = result["paired_vs_current_primary"][f"{neural}/advisory"]["accuracy_delta_ci95"][0]
        f1 = result["metrics"][neural]["advisory"]["macro_f1"]
        baseline_f1 = result["metrics"][BASELINE]["advisory"]["macro_f1"]
        promote = bool(neural != BASELINE and lower > 0 and f1 >= baseline_f1)
        save_json(DEST / "decision.json", {"promote": promote, "primary": neural if promote else BASELINE,
                                         "checker": "advisory", "frozen_choice": neural})


if __name__ == "__main__":
    main()
