"""SVR calibration from Gaze Mouse Control, used by the desktop simulator."""

from __future__ import annotations

import json
from typing import Iterable, List, Sequence, Tuple

from .calibration import CalibrationModel, CalibrationSample


class SvrCalibration:
    kind = "svr"

    def __init__(self, samples: List[CalibrationSample], svr_x, svr_y):
        self.samples = samples
        self.num_samples = len(samples)
        self._svr_x = svr_x
        self._svr_y = svr_y

    @classmethod
    def fit(cls, samples: Iterable[CalibrationSample], min_points: int = 6) -> "SvrCalibration":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR

        rows = list(samples)
        if len(rows) < min_points:
            raise ValueError(f"need at least {min_points} calibration samples")
        features = [list(map(float, s.features)) for s in rows]
        models = []
        for axis in (0, 1):
            model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1000, gamma=0.02, epsilon=0.2))
            models.append(model.fit(features, [float(s.target[axis]) for s in rows]))
        return cls(rows, *models)

    def predict(self, features: Sequence[float]) -> Tuple[float, float]:
        row = [list(features)]
        return float(self._svr_x.predict(row)[0]), float(self._svr_y.predict(row)[0])

    def to_dict(self) -> dict:
        # save samples and refit so we do not unpickle a model file
        return {
            "kind": self.kind,
            "samples": [{"features": [float(v) for v in s.features], "target": list(s.target)} for s in self.samples],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "SvrCalibration":
        return cls.fit(CalibrationSample(s["features"], tuple(s["target"])) for s in data["samples"])


MAPPERS = {"ridge": CalibrationModel, "svr": SvrCalibration}


def load_calibration(text: str):
    data = json.loads(text)
    return MAPPERS[data.get("kind", "ridge")].from_dict(data)
