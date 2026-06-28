"""Sanity-check the Ben Graham transform on a handful of images.

Picks one sample per severity class (when possible) from the APTOS
train.csv and writes a side-by-side grid (raw | preprocessed) to
results/samples/ben_graham_grid.png. Run with:

    python -m src.visualize_preprocessing \
        --data-dir data/aptos2019-blindness-detection \
        --n 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from src.preprocessing import ben_graham

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/aptos2019-blindness-detection")
    p.add_argument("--n", type=int, default=5, help="number of samples")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--out", default="results/samples/ben_graham_grid.png")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    train_csv = data_dir / "train.csv"
    train_imgs = data_dir / "train_images"
    if not train_csv.exists():
        raise SystemExit(
            f"train.csv not found at {train_csv}. Download with:\n"
            "  kaggle competitions download -c aptos2019-blindness-detection -p data\n"
            f"  Expand-Archive data/aptos2019-blindness-detection.zip {data_dir}"
        )

    df = pd.read_csv(train_csv)
    # One per class when possible; if n > 5, fill randomly.
    picks = (
        df.groupby("diagnosis", group_keys=False)
        .apply(lambda g: g.sample(1, random_state=args.seed))
        .head(args.n)
    )
    if len(picks) < args.n:
        extra = df.sample(args.n - len(picks), random_state=args.seed)
        picks = pd.concat([picks, extra])

    fig, axes = plt.subplots(len(picks), 2, figsize=(8, 4 * len(picks)))
    if len(picks) == 1:
        axes = axes[None, :]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for row_idx, (_, row) in enumerate(picks.iterrows()):
        img_path = train_imgs / f"{row['id_code']}.png"
        raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if raw is None:
            print(f"skip missing {img_path}")
            continue
        proc = ben_graham(raw, image_size=args.image_size)

        axes[row_idx, 0].imshow(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
        axes[row_idx, 0].set_title(
            f"raw — class {row['diagnosis']} ({CLASS_NAMES[row['diagnosis']]})"
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
        axes[row_idx, 1].set_title("Ben Graham preprocessed")
        axes[row_idx, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
