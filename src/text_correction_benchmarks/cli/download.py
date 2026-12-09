import argparse
import logging
import os
import shutil
import tempfile
import urllib.request
import zipfile

BASE_URL = "https://ad-publications.informatik.uni-freiburg.de/" \
    "ACL_whitespace_correction_transformer_BHW_2023.materials"
BENCHMARK_WITH_PREDICTIONS_URL = f"{BASE_URL}/benchmarks_with_predictions.zip"
BENCHMARK_URL = f"{BASE_URL}/benchmarks.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Benchmark downloader",
        "Downloads and extracts text correction benchmarks"
    )
    parser.add_argument(
        "-o",
        "--out",
        type=str,
        required=True,
        help="Output directory where benchmarks will be saved and extracted to"
    )
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Do not download predictions, but just the benchmarks"
    )
    return parser.parse_args()


def download(args: argparse.Namespace) -> None:
    logging.basicConfig(format="%(asctime)s [%(name)s] [%(levelname)s] %(message)s", level=logging.INFO)
    logger = logging.getLogger("TEXT_CORRECTION_BENCHMARKS")
    if os.path.exists(args.out):
        logger.error(f"output directory {args.out} already exists")
        return

    if args.no_predictions:
        url = BENCHMARK_URL
    else:
        url = BENCHMARK_WITH_PREDICTIONS_URL

    logger.info(f"downloading text correction benchmarks from {url}")
    with tempfile.TemporaryFile() as tmp_file:
        with urllib.request.urlopen(url) as response:
            shutil.copyfileobj(response, tmp_file)
        with zipfile.ZipFile(tmp_file) as zip_file:
            zip_file.extractall(args.out)

    logger.info(
        f"downloaded and extracted text correction benchmarks to {args.out}"
    )


def main() -> None:
    download(parse_args())


if __name__ == "__main__":
    main()
