"""Model-free user-facing regression test of the short-side presence change."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[2]
sys.path.insert(0, str(OUTPUTS))
import review_combined as combined


class FakeVector:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self, *boxes):
        self.xyxy = FakeVector(list(boxes))
        self.conf = FakeVector([.91] * len(boxes))
        self.cls = FakeVector([0] * len(boxes))

    def __len__(self):
        return len(self.xyxy.values)


class FakeDetector:
    names = ["vegetable"]

    def __init__(self, *boxes):
        self.boxes = FakeBoxes(*boxes)

    def predict(self, **failure_if_missing_args):
        return [SimpleNamespace(boxes=self.boxes)]


def main():
    with TemporaryDirectory(prefix="board-guard-regression-") as temporary:
        root = Path(temporary)
        image = root / "image.png"
        destination = root / "cli_result"
        Image.new("RGB", (1200, 640), "white").save(image)
        detectors = {"board": FakeDetector([200, 40, 880, 600]), "food": FakeDetector([290, 150, 360, 250])}
        try:
            with patch.object(combined, "load_detectors", return_value=detectors), patch.object(
                sys, "argv", ["review_combined.py", str(image), "--no-vlm", "--output-dir", str(destination)]
            ):
                combined.main()
            error = None
        except Exception as e:
            error = {"type": type(e).__name__, "text": str(e)}
        result = json.loads((destination / "result.json").read_text(encoding="utf-8"))
        details = {
            "synthetic": True,
            "script_sha256": hashlib.sha256(Path(combined.__file__).read_bytes()).hexdigest(),
            "width": 1200, "height": 640, "board_box_xyxy": [200, 40, 880, 600], "food_box_xyxy": [290, 150, 360, 250],
            "board_area_fraction": 680*560/(1200*640), "cli_error": error,
            "cli_outputs_created": sorted(f.name for f in destination.iterdir()),
            "report_guard": result["presence_guard"], "presence": result["board_presence"], "position_usable": result["position_usable"],
            "food_regions": result["food_regions"],
        }
        (HERE/"presence_guard_regression.json").write_text(json.dumps(details, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(details, indent=2))


if __name__=="__main__":
    main()
