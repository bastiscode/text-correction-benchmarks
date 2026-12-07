import argparse

from text_correction_benchmarks.cli import baseline, download, evaluate
from text_correction_benchmarks.version import __version__


def main() -> None:
    parser = argparse.ArgumentParser("tcb", description="Benchmarks and evaluation tools for text correction tasks")
    parser.add_argument("-v", "--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, module, help in [
        ("evaluate", evaluate, "Evaluate predictions on benchmarks"),
        ("baseline", baseline, "Run a baseline on corrupted text"),
        ("download", download, "Download and extract the benchmarks"),
    ]:
        command = commands.add_parser(name, help=help, description=help)
        module.add_arguments(command)
        command.set_defaults(run=module.run)
    args = parser.parse_args()
    args.run(args)
