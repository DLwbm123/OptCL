"""Draw completed benchmarks only."""
from pathlib import Path
import sys
import importlib.util

here = Path(__file__).resolve().parent
location = here.parent/"cifar_transfer_v180"/"plot.py"
spec = importlib.util.spec_from_file_location("panels", location)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


def render():
    for prefix, title in [("task-", "CIFAR-100   任务增量   ·   AlexNet，无回放"),
                          ("class-", "CIFAR-100   类增量重建   ·   ResNet-18 与 DER++")]:
        if (here/"results"/(prefix+"decision.json")).exists():
            panel.draw(here/"results", title, "统一步幅", prefix)


if __name__ == "__main__":
    render()
