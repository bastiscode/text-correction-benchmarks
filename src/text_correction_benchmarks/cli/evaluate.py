import argparse
import os

from text_correction_benchmarks import metrics
from text_correction_benchmarks.table import generate_table

METRIC_TO_NAME = {
    "bin_f1": "F1",
    "seq_acc": "Sequence accuracy",
    "word_acc": "Word accuracy",
    "mned": "MNED",
    "sec_f1_micro": "Micro F1",
    "sec_f1_seq": "Sequence-averaged F1",
    "wsc_f1_micro": "Micro F1",
    "wsc_f1_seq": "Sequence-averaged F1",
}

LARGER_IS_BETTER = {
    "bin_f1": True,
    "seq_acc": True,
    "word_acc": True,
    "mned": False,
    "sec_f1_micro": True,
    "sec_f1_seq": True,
    "wsc_f1_micro": True,
    "wsc_f1_seq": True,
}

TASK_TO_NAME = {
    "seds": "Sequence-level spelling error detection",
    "sedw": "Word-level spelling error detection",
    "sec": "Spelling error correction",
    "wsc": "Whitespace correction",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Evaluation script for most common text correction tasks."
    )
    parser.add_argument(
        "-b",
        "--benchmarks",
        type=str,
        nargs="+",
        help="Paths to the benchmark directories containing input and groundtruth files."
    )
    parser.add_argument(
        "-m",
        "--metric",
        type=str,
        default=None,
        help="Name of the metric to evaluate. Only necessary if multiple benchmarks are specified. "
        "On a single benchmark, all metrics are evaluated."
    )
    prediction_group = parser.add_mutually_exclusive_group()
    prediction_group.add_argument(
        "-f",
        "--files",
        type=str,
        default=None,
        nargs="+",
        help="Paths to the prediction files as output by text correction models."
    )
    prediction_group.add_argument(
        "-d",
        "--dir",
        type=str,
        default=None,
        help="Path to a directory containing prediction files as output by text correction models."
    )
    parser.add_argument(
        "--sort",
        type=str,
        default=None,
        help="Sort evaluations by the given metric. If not specified, "
        "the order is equal to the order in which the predictions were given."
    )
    parser.add_argument(
        "--highlight",
        action="store_true",
        help="Highlight the best predictions per benchmark or per metric in yellow."
    )
    parser.add_argument(
        "--disallow-subset",
        action="store_true",
        help="Require the predictions to have as many lines as the groundtruths, by default they can have fewer."
    )
    return parser.parse_args()


def load_text_file(path: str) -> list[str]:
    with open(path, encoding="utf8") as inf:
        return [line.strip() for line in inf]


def evaluate(
    corrupted_file: str,
    groundtruth_file: str,
    predicted_file: str,
    metric_keys: list[str],
    lowercase_file: str | None,
    disallow_subset: bool
) -> list[tuple[str, str, float]]:
    groundtruths = load_text_file(groundtruth_file)
    corrupted = load_text_file(corrupted_file)
    assert len(groundtruths) == len(corrupted), \
        "expected the same number of lines in the groundtruth and corrupted files, " \
        f"but got {len(groundtruths)} and {len(corrupted)}"

    predictions = load_text_file(predicted_file)
    if lowercase_file is not None:
        lowercase_lines = [
            bool(int(lower))
            for lower in load_text_file(lowercase_file)
        ]
    else:
        lowercase_lines = [False] * len(predictions)

    if disallow_subset:
        assert len(predictions) == len(groundtruths) and len(predictions) == len(lowercase_lines), \
            "expected the same number of lines in groundtruth, prediction, and lowercase files, " \
            f"but got {len(groundtruths)}, {len(predictions)}, and {len(lowercase_lines)}"
    else:
        groundtruths = groundtruths[:len(predictions)]
        corrupted = corrupted[:len(predictions)]
        lowercase_lines = lowercase_lines[:len(predictions)]

    predictions = [
        p.lower() if lower else p
        for p, lower in zip(predictions, lowercase_lines)
    ]

    outputs = []
    # counts for the f1 scores, shared by the micro and sequence-averaged variants
    counts = None

    for metric in metric_keys:
        metric_name = METRIC_TO_NAME[metric]
        if metric == "bin_f1":
            binary_predictions = [
                bool(int(p))
                for prediction in predictions
                for p in prediction.split()
            ]
            binary_labels = [
                bool(int(lab))
                for label in groundtruths
                for lab in label.split()
            ]
            f1, _, _ = metrics.binary_f1(
                binary_predictions, binary_labels
            )
            outputs.append((metric_name, f"{f1 * 100:.2f}", f1))

        elif metric == "word_acc":
            word_predictions = [
                p
                for prediction in predictions
                for p in prediction.split()
            ]
            word_groundtruths = [
                lab
                for label in groundtruths
                for lab in label.split()
            ]

            accuracy = metrics.accuracy(word_predictions, word_groundtruths)
            outputs.append(
                (metric_name, f"{accuracy * 100:.2f}", accuracy)
            )

        elif metric == "seq_acc":
            accuracy = metrics.accuracy(predictions, groundtruths)
            outputs.append(
                (metric_name, f"{accuracy * 100:.2f}", accuracy)
            )

        elif metric == "mned":
            mned = metrics.mean_normalized_edit_distance(
                predictions, groundtruths
            )
            outputs.append((metric_name, f"{mned:.4f}", mned))

        elif metric in ("sec_f1_micro", "sec_f1_seq"):
            if counts is None:
                counts = metrics.spelling_correction_counts(corrupted, predictions, groundtruths)
            f1, _, _ = metrics.f1_from_counts(counts, sequence_averaged=metric == "sec_f1_seq")
            outputs.append((metric_name, f"{f1 * 100:.2f}", f1))

        elif metric in ("wsc_f1_micro", "wsc_f1_seq"):
            if counts is None:
                counts = metrics.whitespace_correction_counts(corrupted, predictions, groundtruths)
            f1, _, _ = metrics.f1_from_counts(counts, sequence_averaged=metric == "wsc_f1_seq")
            outputs.append((metric_name, f"{f1 * 100:.2f}", f1))

        else:
            raise ValueError(f"unknown metric {metric}")

    return outputs


def parse_benchmark(benchmark: str) -> tuple[str, str, str] | None:
    if not os.path.exists(benchmark) or os.path.isfile(benchmark):
        return None
    split = os.path.abspath(benchmark).rstrip("/").split("/")
    if len(split) < 2:
        raise RuntimeError(
            f"expected the benchmark directory {benchmark} to have at least one "
            f"parent directory specifying the task, but got {split}"
        )
    task = split[-2]
    benchmark_name = split[-1]
    return benchmark, task, benchmark_name


def metrics_from_task(task: str) -> list[str]:
    if task == "seds":
        return ["bin_f1", "seq_acc"]
    elif task == "sedw":
        return ["bin_f1", "word_acc"]
    elif task == "sec":
        return ["sec_f1_micro", "sec_f1_seq", "mned"]
    elif task == "wsc":
        return ["wsc_f1_micro", "wsc_f1_seq", "seq_acc"]
    else:
        raise ValueError(f"unknown task {task}")


def list_dir(path: str) -> list[str]:
    return [
        os.path.join(path, file)
        for file in os.listdir(path)
        if os.path.isfile(os.path.join(path, file))
    ]


def run(args: argparse.Namespace) -> None:
    benchmarks = []
    for benchmark in args.benchmarks:
        parsed_benchmark = parse_benchmark(benchmark)
        if parsed_benchmark is not None:
            benchmarks.append(parsed_benchmark)

    if len(benchmarks) == 0:
        raise RuntimeError("no valid benchmarks specified")

    elif len(benchmarks) == 1:
        benchmark, task, benchmark_name = benchmarks[0]
        metric_keys = metrics_from_task(task)
        task_name = TASK_TO_NAME[task]
        metric_names = [METRIC_TO_NAME[metric] for metric in metric_keys]

        if args.files is not None:
            predictions = args.files
        elif args.dir is not None:
            predictions = [
                os.path.join(args.dir, file)
                for file in os.listdir(args.dir)
            ]
        else:
            prediction_dir = os.path.join(benchmark, "predictions")
            assert os.path.exists(prediction_dir) and os.path.isdir(prediction_dir), \
                f"expected a subdirectory 'predictions' in {benchmark} if neither --files/-f nor --dir/-d is specified"
            predictions = list_dir(prediction_dir)

        benchmark_predictions = [predictions]

    else:
        assert all(task == benchmarks[0][1] for _, task, _ in benchmarks), \
            "expected all benchmarks to be for the same task if multiple benchmarks are specified"
        _, task, _ = benchmarks[0]
        metric_keys = metrics_from_task(task)
        task_name = TASK_TO_NAME[task]
        assert args.metric is not None, \
            "expected --metric/-m if multiple benchmarks are specified"
        metric_names = [METRIC_TO_NAME[metric] for metric in metric_keys]
        assert args.metric in metric_names, \
            f"expected --metric/-m to be one of {metric_names} for task {task_name}, but got '{args.metric}'"
        metric_idx = metric_names.index(args.metric)
        metric_keys = [metric_keys[metric_idx]]
        metric_names = [args.metric]

        benchmark_predictions = []
        for benchmark, *_ in benchmarks:
            prediction_dir = os.path.join(benchmark, "predictions")
            assert os.path.exists(prediction_dir) and os.path.isdir(prediction_dir), \
                "expected a subdirectory 'predictions' in each benchmark directory when " \
                f"evaluating on multiple benchmarks, but got none in {benchmark}"
            predictions = list_dir(prediction_dir)
            benchmark_predictions.append(predictions)

    if all(len(predictions) == 0 for predictions in benchmark_predictions):
        raise RuntimeError("no benchmark predictions")

    try:
        benchmark_evaluations = []
        for (benchmark, *_), predictions in zip(benchmarks, benchmark_predictions):
            in_file = os.path.join(benchmark, "corrupt.txt")
            gt_file = os.path.join(benchmark, "correct.txt")
            lc_file = os.path.join(benchmark, "lowercase.txt")
            evaluations = []
            for pred_file in predictions:
                evaluation = evaluate(
                    corrupted_file=in_file,
                    groundtruth_file=gt_file,
                    predicted_file=pred_file,
                    metric_keys=metric_keys,
                    # lowercase only respected for sec benchmarks
                    lowercase_file=lc_file if os.path.exists(
                        lc_file
                    ) and task == "sec" else None,
                    disallow_subset=args.disallow_subset
                )
                pred_name, _ = os.path.splitext(os.path.split(pred_file)[-1])
                evaluations.append((pred_name, evaluation))
            benchmark_evaluations.append(evaluations)

    except Exception as e:
        raise RuntimeError(
            f"encountered exception during evaluation: '{e}'.\n"
        )

    if len(benchmark_evaluations) == 1:
        evaluations = benchmark_evaluations[0]
        _, _, benchmark_name = benchmarks[0]
        if args.sort is not None:
            assert args.sort in metric_names, \
                f"expected --sort to be one of {metric_names}, but got '{args.sort}'"
            sort_idx = metric_names.index(args.sort)
            larger_is_better = LARGER_IS_BETTER[metric_keys[sort_idx]]
            evaluations = sorted(
                evaluations, key=lambda e: e[1][sort_idx][2], reverse=larger_is_better
            )
        data = [
            [name] + [formatted_value for _, formatted_value, *_ in evaluation]
            for (name, evaluation) in evaluations
        ]
        if args.highlight:
            highlight = set()
            for i in range(len(metric_names)):
                larger_is_better = LARGER_IS_BETTER[metric_keys[i]]
                indices_and_scores = [
                    (j, evaluation[i][2])
                    for j, (_, evaluation) in enumerate(evaluations)
                ]
                best_idx, _ = sorted(
                    indices_and_scores,
                    key=lambda e: e[1], reverse=larger_is_better
                )[0]
                highlight.add((best_idx, i + 1))
        else:
            highlight = None

        output_table = generate_table(
            headers=[
                [task_name] + [""] * len(metric_names),
                [benchmark_name] + metric_names
            ],
            data=data,
            highlight=highlight,
            alignments=["left"] + ["right"] * len(metric_names)
        )

    else:
        assert len(metric_names) == 1
        larger_is_better = LARGER_IS_BETTER[metric_keys[0]]
        model_names = set()
        data_dict = {}
        for (*_, benchmark_name), evaluations in zip(benchmarks, benchmark_evaluations):
            if benchmark_name not in data_dict:
                data_dict[benchmark_name] = {}
            for (name, evaluation) in evaluations:
                assert len(evaluation) == 1
                data_dict[benchmark_name][name] = evaluation[0]
                model_names.add(name)
        model_names = sorted(model_names)
        data = [
            [name] + [
                "-" if name not in data_dict[benchmark_name]
                else data_dict[benchmark_name][name][1]
                for *_, benchmark_name in benchmarks
            ]
            for name in model_names
        ]
        if args.highlight:
            highlight = set()
            missing_score = float("-inf") if larger_is_better else float("inf")
            for i in range(len(benchmarks)):
                benchmark_name = benchmarks[i][2]
                indices_and_scores = [(
                    j,
                    data_dict[benchmark_name][model_name][2]
                    if model_name in data_dict[benchmark_name] else missing_score
                )
                    for j, model_name in enumerate(model_names)
                ]
                best_idx, _ = sorted(
                    indices_and_scores,
                    key=lambda e: e[1], reverse=larger_is_better
                )[0]
                highlight.add((best_idx, i + 1))
        else:
            highlight = None

        output_table = generate_table(
            headers=[
                [task_name] + [""] * len(benchmarks),
                metric_names + [
                    benchmark_name
                    for *_, benchmark_name in benchmarks
                ]
            ],
            data=data,
            highlight=highlight,
            alignments=["left"] + ["right"] * len(benchmark_evaluations)
        )

    print(output_table)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
