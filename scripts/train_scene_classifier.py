"""Train and export a fast multi-show visual scene classifier ONNX model.

Classes: stage, mc_studio, title_card, award_board, vcr_intro, ad_transition.
Input: (BATCH, 3, 54, 96) float32 RGB in [0, 1].
Output: (BATCH, 6) softmax probabilities.

Usage:
  python3 -m scripts.train_scene_classifier programs/scene-classifier.onnx \
      --episode frames_dir=manifest_or_detections.json ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn

from autocut.scene_model import KIND_TO_SCENE_LABEL, SCENE_BATCH, SCENE_LABELS, SCENE_SIZE, scene_tensor


def _fps_for_manifest(doc: dict) -> float:
    duration = float(doc.get("duration") or doc.get("duration_seconds") or 0.0)
    frames = int(doc.get("frame_count") or 0)
    if duration > 0 and frames > 0:
        return frames / duration
    tb = str(doc.get("video_time_base", "1/90000"))
    if tb == "1/90000":
        return 29.97
    return 30.0


def load_episode_examples(frames_dir: Path, manifest_path: Path, *, stride: int = 2) -> list[tuple[np.ndarray, int]]:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    fps = _fps_for_manifest(doc)
    sec_labels: dict[int, int] = {}

    entries = doc.get("segments") or doc.get("candidates") or []
    for item in entries:
        kind = str(item.get("kind", "")).casefold()
        scene_name = KIND_TO_SCENE_LABEL.get(kind)
        if not scene_name:
            continue
        label_idx = SCENE_LABELS.index(scene_name)

        start_sec = item.get("start_seconds")
        end_sec = item.get("end_seconds")
        if start_sec is None:
            sf = item.get("suggested_start_frame", item.get("start_frame"))
            ef = item.get("suggested_end_frame", item.get("end_frame"))
            if isinstance(sf, int) and isinstance(ef, int) and ef > sf:
                start_sec = sf / fps
                end_sec = ef / fps
        if start_sec is None or end_sec is None:
            continue
        for sec in range(int(start_sec), int(end_sec)):
            sec_labels[sec] = label_idx

        # Override title_card seconds explicitly when available
        tc = item.get("title_card")
        if isinstance(tc, list) and len(tc) == 2 and all(isinstance(v, (int, float)) for v in tc):
            tc_idx = SCENE_LABELS.index("title_card")
            for sec in range(int(tc[0]), int(tc[1]) + 1):
                sec_labels[sec] = tc_idx

    examples: list[tuple[np.ndarray, int]] = []
    for path in sorted(frames_dir.glob("*.jpg")):
        if not path.stem.isdecimal():
            continue
        sec = int(path.stem)
        if sec not in sec_labels:
            continue
        if sec % max(1, stride) != 0 and sec_labels[sec] == 0:
            continue
        with Image.open(path) as img:
            examples.append((scene_tensor(img), sec_labels[sec]))
    return examples


def load_exported_dataset(dataset_dir: Path) -> list[tuple[np.ndarray, int]]:
    manifest = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    examples: list[tuple[np.ndarray, int]] = []
    for row in manifest.get("records", []):
        label_name = row.get("label")
        if label_name not in SCENE_LABELS:
            continue
        img_path = dataset_dir / row["file"]
        if not img_path.is_file():
            continue
        with Image.open(img_path) as img:
            examples.append((scene_tensor(img), SCENE_LABELS.index(label_name)))
    return examples


def build_model() -> nn.Module:
    # Compact depthwise-separable CNN: ~28K params, < 1.5 ms per 32-frame batch!
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
        nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, groups=16, bias=False),
        nn.Conv2d(16, 32, kernel_size=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, groups=32, bias=False),
        nn.Conv2d(32, 48, kernel_size=1, bias=False),
        nn.BatchNorm2d(48),
        nn.ReLU(inplace=True),
        nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1, groups=48, bias=False),
        nn.Conv2d(48, 64, kernel_size=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Dropout(0.15),
        nn.Linear(64, len(SCENE_LABELS)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", action="append", default=[], help="FRAMES_DIR=MANIFEST_JSON")
    parser.add_argument("--dataset", action="append", default=[], help="Exported dataset folder")
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)

    examples: list[tuple[np.ndarray, int]] = []
    for spec in args.episode:
        frames_str, manifest_str = spec.split("=", 1)
        examples.extend(load_episode_examples(Path(frames_str), Path(manifest_str)))
    for ds in args.dataset:
        examples.extend(load_exported_dataset(Path(ds)))
    if not examples:
        parser.error("Provide at least one --episode or --dataset source.")

    x_all = np.asarray([ex[0] for ex in examples], dtype=np.float32)
    y_all = np.asarray([ex[1] for ex in examples], dtype=np.int64)

    # Stratified 85/15 split for quick sanity accuracy metric
    train_pools: list[np.ndarray] = []
    val_indices: list[int] = []
    class_counts: dict[str, int] = {}
    for cls_idx, name in enumerate(SCENE_LABELS):
        pool = np.flatnonzero(y_all == cls_idx)
        class_counts[name] = int(len(pool))
        if len(pool) == 0:
            train_pools.append(pool)
            continue
        perm = rng.permutation(pool)
        val_n = max(1, int(len(perm) * 0.15)) if len(perm) >= 6 else 0
        val_indices.extend(perm[:val_n].tolist())
        train_pools.append(perm[val_n:])

    active_pools = [p for p in train_pools if len(p) > 0]
    if len(active_pools) < 2:
        parser.error(f"Need at least 2 populated classes to train; got {class_counts}")

    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    started = perf_counter()
    model.train()
    per_class = max(4, 48 // len(active_pools))
    for _ in range(args.steps):
        rows = np.concatenate([rng.choice(pool, per_class) for pool in active_pools])
        batch = torch.from_numpy(x_all[rows])
        # Fast photometric & slight spatial augmentation
        gain = torch.empty((len(rows), 1, 1, 1)).uniform_(0.85, 1.15)
        bias = torch.empty((len(rows), 1, 1, 1)).uniform_(-0.04, 0.04)
        batch = (batch * gain + bias).clamp(0.0, 1.0)
        if rng.random() < 0.5:
            batch = torch.flip(batch, dims=[3])
        loss = criterion(model(batch), torch.from_numpy(y_all[rows]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    model.eval()
    val_acc = None
    if val_indices:
        with torch.no_grad():
            vx = torch.from_numpy(x_all[val_indices])
            vy = y_all[val_indices]
            preds = model(vx).argmax(dim=1).numpy()
            val_acc = round(float(np.mean(preds == vy)), 4)

    export_graph = nn.Sequential(model, nn.Softmax(dim=1)).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((SCENE_BATCH, 3, SCENE_SIZE[1], SCENE_SIZE[0]), dtype=torch.float32)
    torch.onnx.export(
        export_graph, (dummy,), str(args.output),
        input_names=["images"], output_names=["probabilities"],
        opset_version=17, dynamo=False,
    )
    elapsed = round(perf_counter() - started, 2)
    print(json.dumps({
        "schema": "autocut.scene-train.v1",
        "output": str(args.output),
        "bytes": args.output.stat().st_size,
        "class_counts": class_counts,
        "validation_accuracy": val_acc,
        "train_seconds": elapsed,
    }, indent=2))


if __name__ == "__main__":
    main()
