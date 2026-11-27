"""Sample distinct new scenes and cache frozen Qwen features for a confirmation check."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import os

import numpy as np

from nslcot.backend import QwenBackend
from nslcot.data import CAMERAS, binary_label, image_relpath, question_intent
from nslcot.images import compose_view
from nslcot.io import ROOT, append_jsonl, digest, file_hash, load_json, read_jsonl, save_json


DEST = ROOT / "results/dec_update/fresh"
SEED = "dec-quick-update-holdout-v1"
SCENES = 50
CATEGORIES = ("perception", "prediction", "planning")


def sample(raw, prior, archive_names):
    excluded_scenes = {r["scene_id"] for r in prior}
    excluded_images = {p for r in prior for p in r["images"].values()}
    rows, labels, picked_images = [], {}, set()
    for scene in sorted(raw, key=lambda key: digest([SEED, key])):
        if scene in excluded_scenes:
            continue
        frames = raw[scene].get("key_frames", {})
        for frame in sorted(frames, key=lambda key: digest([SEED, key])):
            item = frames[frame]
            images = {c: image_relpath(p) for c, p in item.get("image_paths", {}).items() if c in CAMERAS}
            paths = set(images.values())
            if len(images) != 6 or not paths <= archive_names or paths & (excluded_images | picked_images):
                continue
            selected = []
            for category in CATEGORIES:
                candidates = defaultdict(set)
                for qa in item.get("QA", {}).get(category, []):
                    q = qa.get("Q")
                    y = binary_label(q, qa.get("A"))
                    if y is not None:
                        candidates[q.strip()].add(y)
                valid = [q for q, answers in candidates.items() if len(answers) == 1]
                if valid:
                    q = min(valid, key=lambda q: (
                        question_intent(q) not in {"proceed", "stop"}, digest([SEED, scene, frame, category, q])))
                    selected.append((category, q, next(iter(candidates[q]))))
            if len(selected) != len(CATEGORIES):
                continue
            for category, q, y in selected:
                rid = digest([SEED, scene, frame, category, q])[:24]
                rows.append({"id": rid, "scene_id": scene, "frame_id": frame, "category": category,
                             "question": q, "images": images, "intent": question_intent(q), "split": "dec_fresh"})
                labels[rid] = y
            picked_images.update(paths)
            break
        if len(rows) == SCENES * len(CATEGORIES):
            break
    if len(rows) != SCENES * len(CATEGORIES):
        raise ValueError("Unable to build the fixed holdout with all three categories")
    return rows, labels


def archive_member(name):
    parts = Path(name).parts
    if "samples" in parts:
        return str(Path(*parts[parts.index("samples"):]))
    return None


def prepare(source):
    pilot = load_json(ROOT / "data/processed/manifest.json")
    diag = load_json(ROOT / "results/final_demo/manifest.json")
    with ZipFile(source / "drivelm_images.zip") as archive:
        members = {archive_member(n): n for n in archive.namelist()}
        rows, labels = sample(load_json(source / "v1_0_train_nus.json"), pilot + diag, members.keys())
        policy = {
            "seed": SEED,
            "scenes": SCENES,
            "questions": len(rows),
            "sampling": "First eligible frame in each hash-ordered scene, one binary question per category. Excludes all pilot and targeted diagnostic scenes and image paths.",
            "manifest_sha256": digest(rows),
            "labels_sha256": digest(labels),
            "validation_selection_sha256": file_hash(DEST.parent / "selection.json"),
        }
        protocol = DEST / "protocol.json"
        if protocol.exists() and load_json(protocol) != policy:
            raise ValueError("Previously frozen holdout differs")
        save_json(protocol, policy)
        save_json(DEST / "manifest.json", rows)
        save_json(DEST / "labels.json", labels)
        previous_hashes = {file_hash(ROOT / "data/images" / p)
                           for p in {path for r in pilot + diag for path in r["images"].values()}}
        for p in {path for r in rows for path in r["images"].values()}:
            dest = ROOT / "data/images" / p
            if not dest.resolve().is_relative_to((ROOT / "data/images").resolve()):
                raise ValueError("Image path escaped the image directory")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(members[p]))
            if file_hash(dest) in previous_hashes:
                raise ValueError("Fresh holdout shares image bytes with a prior split")
    print(f"Frozen {len(rows)} questions from {SCENES} new scenes", flush=True)
    return rows


def cache_features(rows, *, facts=False):
    import torch

    torch.set_num_threads(6)
    feature_dir = DEST / "features"
    feature_dir.mkdir(exist_ok=True)
    pending = [r for r in rows if not (feature_dir / f"{r['id']}.npy").exists()]
    facts_path = DEST / "facts.jsonl"
    done = {row["frame_id"] for row in read_jsonl(facts_path)}
    if not pending and (not facts or len(done) == SCENES):
        print("All fresh holdout features are already cached", flush=True)
        return
    config = load_json(ROOT / "configs/pilot.json")
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["frame_id"]].append(row["question"])
    backend = QwenBackend(config, provenance_path=DEST / "runtime.json")
    prior_runtime = load_json(DEST / "feature_protocol.json") if (DEST / "feature_protocol.json").exists() else None
    feature_protocol = {"manifest_sha256": digest(rows), "runtime": backend.provenance}
    if prior_runtime is not None and prior_runtime != feature_protocol:
        raise ValueError("Existing fresh features used a different runtime or manifest")
    save_json(DEST / "feature_protocol.json", feature_protocol)
    print(f"Frozen Qwen ready on {backend.device}, {backend.dtype}", flush=True)
    for idx, row in enumerate(pending, 1):
        view = compose_view(row["images"], ROOT / "data/images", by_frame[row["frame_id"]],
                            all_cameras=True, width=config["view_width"], height=config["view_height"])
        vector, timing = backend.feature(view, row["question"])
        with NamedTemporaryFile(dir=feature_dir, delete=False) as handle:
            np.save(handle, vector)
        os.replace(handle.name, feature_dir / f"{row['id']}.npy")
        if idx == 1 or idx % 10 == 0 or idx == len(pending):
            print(f"Fresh features {idx}/{len(pending)} ({timing['total_seconds']:.2f}s last query)", flush=True)
    if facts:
        frames = {r["frame_id"]: r for r in rows}
        for fid, row in frames.items():
            if fid in done:
                continue
            questions = by_frame[fid]
            view = compose_view(row["images"], ROOT / "data/images", questions,
                                all_cameras=True, width=config["view_width"], height=config["view_height"])
            observed, raw, timing = backend.facts(view, questions)
            append_jsonl(facts_path, {"frame_id": fid, "facts": observed, "raw_response": raw, "timing": timing})
            done.add(fid)
            if len(done) == 1 or len(done) % 5 == 0:
                print(f"Fresh facts {len(done)}/{len(frames)} ({timing['total_seconds']:.2f}s last frame)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--facts", action="store_true", help="Also run the original frame-level Qwen fact prompt.")
    args = parser.parse_args()
    rows = prepare(args.raw_dir)
    cache_features(rows, facts=args.facts)


if __name__ == "__main__":
    main()
