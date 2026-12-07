import argparse
import sys
from collections.abc import Iterable

from text_correction_benchmarks import text
from text_correction_benchmarks.baselines import Baselines, get_baseline


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "baseline",
        choices=[
            baseline
            for key, baseline in vars(Baselines).items()
            if not key.startswith("_")
        ],
        help="The baseline to run"
    )
    parser.add_argument(
        "--task",
        choices=["seds", "sedw", "sec", "wsc", "gec"],
        default=None,
        help="Specify the task to run the baseline on, "
        "only required for general models that can do all tasks"
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "-t",
        "--text",
        type=str,
        default=None,
        help="Run baseline on this text instead of stdin"
    )
    input_group.add_argument(
        "-f",
        "--file",
        type=str,
        default=None,
        help="Run baseline on this file instead of stdin"
    )
    parser.add_argument(
        "-o",
        "--out",
        type=str,
        default=None,
        help="Path to output file, if not specified output to stdout"
    )
    parser.add_argument(
        "-n",
        "--normalization",
        type=str,
        default=None,
        help="Normalization to apply to the input text before running the baseline"
    )
    parser.add_argument(
        "--dictionary",
        type=str,
        default=None,
        help="Path to a dictionary file, only used for dictionary-based baselines"
    )


def prepare(sequences: Iterable[str], normalization: str | None = None) -> Iterable[str]:
    for s in sequences:
        s = text.clean(s)
        if normalization is not None:
            s = text.normalize(s, normalization)
        yield s


def run(args: argparse.Namespace) -> None:
    baseline = get_baseline(**vars(args))
    if args.text is not None:
        sequences = [args.text]
    elif args.file is not None:
        sequences = open(args.file, encoding="utf8")
    else:
        sequences = sys.stdin

    if args.out is not None:
        of = open(args.out, "w", encoding="utf8")
    else:
        of = None

    for s in baseline.run(prepare(sequences, args.normalization)):
        if of is not None:
            of.write(f"{s}\n")
        else:
            print(s)

    if of is not None:
        of.close()
    if args.file is not None:
        sequences.close()
