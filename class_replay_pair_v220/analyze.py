from pathlib import Path
from paired import compare


def analyze():
    return compare(Path(__file__).resolve().parent, "matrix_scale_v176", "paper", 1420)


if __name__ == "__main__":
    analyze()
