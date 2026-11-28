import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


SENTIMENT_MAP = {"नकारात्मक": 0, "तटस्थ": 1, "सकारात्मक": 2}
DEFAULT_SOURCE = PROJECT_ROOT.parent / (
    "Sifting-Truth-from-Spectacle-A-Multimodal-Hindi-Dataset-for-Misinformation-Detection-main"
) / "DATASET.csv"


def download_image(url: str, destination: Path) -> tuple[bool, str]:
    if destination.is_file():
        try:
            with Image.open(destination) as image:
                image.verify()
            return True, "cached"
        except Exception:
            destination.unlink(missing_ok=True)

    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "IndicSent-M research dataset preparation"})
            with urlopen(request, timeout=25) as response:
                content = response.read(20 * 1024 * 1024 + 1)
            if len(content) > 20 * 1024 * 1024:
                return False, "image exceeds 20 MB"
            temporary = destination.with_suffix(".part")
            temporary.write_bytes(content)
            with Image.open(temporary) as image:
                image.verify()
            temporary.replace(destination)
            return True, "downloaded"
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            if attempt == 2:
                return False, str(error)
            time.sleep(0.5 * (attempt + 1))
    return False, "download failed"


def split_dataset(data: pd.DataFrame, output_dir: Path, seed: int) -> None:
    train_df, remaining = train_test_split(
        data,
        test_size=0.2,
        random_state=seed,
        stratify=data["sentiment"],
    )
    val_df, test_df = train_test_split(
        remaining,
        test_size=0.5,
        random_state=seed,
        stratify=remaining["sentiment"],
    )
    columns = ["image_path", "ocr_text", "language", "sentiment", "offensive", "dataset_source"]
    for name, split in (("train", train_df), ("val", val_df), ("test", test_df)):
        split[columns].to_csv(output_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(split)} samples; {split['sentiment'].value_counts().sort_index().to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Sifting-Truth Hindi sentiment data for IndicSent-M.")
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE, help="Source DATASET.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/sifting_truth")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if not args.input.is_file():
        parser.error(f"Dataset not found: {args.input}")

    source = pd.read_csv(args.input)
    required = {"Title", "main_news", "Image_link", "sentiment"}
    missing = required.difference(source.columns)
    if missing:
        parser.error(f"Missing required dataset columns: {', '.join(sorted(missing))}")

    data = source.drop_duplicates(subset=["Image_link"], keep="first").copy()
    data["sentiment"] = data["sentiment"].astype(str).str.strip().map(SENTIMENT_MAP)
    data = data.dropna(subset=["sentiment", "Image_link", "Title", "main_news"]).copy()
    data["sentiment"] = data["sentiment"].astype(int)
    data["ocr_text"] = (
        data["Title"].fillna("").astype(str).str.strip()
        + "\n"
        + data["main_news"].fillna("").astype(str).str.strip()
    ).str.strip()
    data = data[data["ocr_text"].str.len() > 0].reset_index(drop=True)

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    image_paths = [image_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.jpg" for url in data["Image_link"]]
    results: list[tuple[bool, str] | None] = [None] * len(data)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_rows = {
            pool.submit(download_image, url, path): index
            for index, (url, path) in enumerate(zip(data["Image_link"], image_paths))
        }
        completed = 0
        for future in as_completed(future_rows):
            index = future_rows[future]
            results[index] = future.result()
            completed += 1
            if completed % 250 == 0 or completed == len(data):
                print(f"Images: {completed}/{len(data)}")

    valid = [index for index, result in enumerate(results) if result and result[0]]
    failed = len(data) - len(valid)
    if not valid:
        raise RuntimeError("No valid images were downloaded; cannot build multimodal training splits.")
    data = data.iloc[valid].copy().reset_index(drop=True)
    data["image_path"] = [str(image_paths[index].resolve()) for index in valid]
    data["language"] = "hindi"
    data["offensive"] = -1
    data["dataset_source"] = "sifting_truth"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_dataset(data, args.output_dir, args.seed)
    print(f"Prepared {len(data)} samples; skipped {failed} unavailable or invalid images.")
    print(f"Splits and image cache: {args.output_dir}")


if __name__ == "__main__":
    main()