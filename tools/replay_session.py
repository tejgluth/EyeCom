"""Replay JSONL gaze samples through a calibration model."""

from __future__ import annotations

import argparse
import json
from typing import Iterable, List

from eyecom.calibration import CalibrationModel
from eyecom.pipeline import GazePipeline


def load_samples(lines: Iterable[str]) -> List[dict]:
    samples = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if "t" not in item or "features" not in item:
            raise ValueError("sample needs t and features")
        samples.append(item)
    return samples


def replay(model: CalibrationModel, samples: List[dict], screen_size=(1280, 720)) -> List[dict]:
    pipeline = GazePipeline(model=model, screen_size=screen_size)
    events = []
    for sample in samples:
        event = pipeline.process(sample["features"], float(sample["t"]))
        events.append({"t": sample["t"], "x": event.x, "y": event.y, "click": event.click, "progress": event.progress})
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a JSONL gaze recording")
    parser.add_argument("model", help="calibration JSON path")
    parser.add_argument("samples", help="JSONL gaze samples")
    args = parser.parse_args()
    model = CalibrationModel.from_json(open(args.model, encoding="utf-8").read())
    with open(args.samples, encoding="utf-8") as handle:
        events = replay(model, load_samples(handle))
    for event in events:
        print(json.dumps(event))


if __name__ == "__main__":
    main()
