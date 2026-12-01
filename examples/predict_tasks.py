import argparse
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fungidna.invoke import run_task

TASKS = ("taxonomy", "cds", "short_cds", "splice_site", "bgc_boundary")
RANKS = ("phylum", "subphylum", "class", "order", "family")
DEMO_LENGTHS = {
    "taxonomy": 10_000,
    "cds": 600,
    "short_cds": 240,
    "splice_site": 401,
    "bgc_boundary": 10_000,
}


def demo_sequence(task):
    rng = random.Random(0)
    seq = "".join(rng.choice("ACGT") for _ in range(DEMO_LENGTHS[task]))
    if task == "splice_site":
        seq = seq[:200] + "GT" + seq[202:]
    return seq


def main():
    parser = argparse.ArgumentParser(description="Minimal downstream-task example for FungiDNA-FM.")
    parser.add_argument("--task", choices=TASKS, default="cds")
    parser.add_argument("--rank", choices=RANKS, default="phylum")
    parser.add_argument("--fasta", help="input FASTA/FASTQ (default: a random demo sequence "
                                        "of a length the task accepts)")
    args = parser.parse_args()

    if args.fasta:
        fasta = args.fasta
    else:
        handle = tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False)
        handle.write(f">demo\n{demo_sequence(args.task)}\n")
        handle.close()
        fasta = handle.name

    options = {"file_path": fasta, "task": args.task, "variant": "unigram"}
    if args.task == "taxonomy":
        options["rank"] = args.rank
    report = run_task(**options)
    print("variant : unigram")
    print(f"task    : {args.task}" + (f" (rank={args.rank})" if args.task == "taxonomy" else ""))
    print(report.to_json())


if __name__ == "__main__":
    main()
