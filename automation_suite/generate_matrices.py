from pathlib import Path
import argparse
import numpy as np


def save_matrix(path: Path, matrix: np.ndarray) -> None:
    n = matrix.shape[0]
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{n}\n")
        for row in matrix:
            f.write(" ".join(str(float(x)) for x in row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="200,400,800,1200,1600,2000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="input_sets")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]

    for n in sizes:
        a = rng.random((n, n), dtype=np.float64)
        b = rng.random((n, n), dtype=np.float64)
        save_matrix(out_dir / f"A_{n}.txt", a)
        save_matrix(out_dir / f"B_{n}.txt", b)
        print(f"Generated A_{n}.txt and B_{n}.txt")


if __name__ == "__main__":
    main()
