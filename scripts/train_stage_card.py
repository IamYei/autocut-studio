"""Train and export a small title-card CNN from detection or annotation manifests.

Arguments use PROGRAM=/path/to/work where work contains frames/ and detections.json.
Set aside whole episodes for evaluation. Detector manifests are weak labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from autocut.vision import BATCH, LABELS, SIZE, card_crop


def load_examples(spec: str):
    programme, location = spec.split("=", 1)
    root = Path(location)
    label = LABELS.index(programme)
    document = json.loads((root / "detections.json").read_text(encoding="utf-8"))
    labels = {}
    for candidate in document["candidates"]:
        if candidate["kind"] != "stage" or not candidate.get("title_card"):
            continue
        start, end = candidate["title_card"]
        labels.update(dict.fromkeys(range(start, end), label))
    for path in sorted((root / "frames").glob("*.jpg")):
        if not path.stem.isdecimal():
            continue
        with Image.open(path) as image:
            yield card_crop(image), labels.get(int(path.stem), 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("episodes", nargs="+")
    args = parser.parse_args()
    torch.manual_seed(84)
    torch.set_num_threads(4)
    rng = np.random.default_rng(84)
    examples = [example for episode in args.episodes for example in load_examples(episode)]
    images, labels = map(np.asarray, zip(*examples))
    pools = [np.flatnonzero(labels == label) for label in range(len(LABELS))]
    if any(not len(pool) for pool in pools):
        parser.error("Training requires background samples and both programme layouts.")
    graph = nn.Sequential(
        nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(24 * (SIZE[0] // 8) * (SIZE[1] // 8), len(LABELS)),
    )
    optimiser = torch.optim.AdamW(graph.parameters(), lr=.002)
    criterion = nn.CrossEntropyLoss()
    for _ in range(420):
        rows = np.concatenate([rng.choice(pool, 20) for pool in pools])
        batch = torch.from_numpy(images[rows])
        batch = (batch * torch.empty((len(rows), 1, 1, 1)).uniform_(.84, 1.15)
                 + torch.empty((len(rows), 1, 1, 1)).uniform_(-.04, .04)).clamp(0, 1)
        batch = torch.roll(batch, shifts=(int(rng.integers(-1, 2)), int(rng.integers(-2, 3))), dims=(2, 3))
        loss = criterion(graph(batch), torch.from_numpy(labels[rows]))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    export = nn.Sequential(graph.eval(), nn.Softmax(dim=1)).eval()
    torch.onnx.export(export, (torch.zeros(BATCH, 3, SIZE[1], SIZE[0]),), str(args.output),
                      input_names=["images"], output_names=["probabilities"], opset_version=17, dynamo=False)
    print(json.dumps({"examples": dict(zip(LABELS, map(len, pools))), "bytes": args.output.stat().st_size}))


if __name__ == "__main__":
    main()
