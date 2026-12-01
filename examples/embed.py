import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fungidna.representation import RepresentationModel

DEFAULT_SEQUENCE = "ATGGCTAGCTAGCTAGGCTAACCGGTTACGTAGCTAGCATCGATCGATCGTAGCTAGCTAGCTA"


def main():
    parser = argparse.ArgumentParser(description="Minimal Representation example for FungiDNA-FM.")
    parser.add_argument("--variant", choices=("unigram", "snt"), default="unigram")
    parser.add_argument("--sequence", default=DEFAULT_SEQUENCE)
    parser.add_argument("--batch", action="store_true",
                        help="also embed two sequences at once to show the batch shape")
    args = parser.parse_args()

    model = RepresentationModel(variant=args.variant)

    vector = model.embed(args.sequence)
    print(f"variant   : {args.variant}")
    print(f"backbone  : {model.backbone_path}")
    print(f"sequence  : {len(args.sequence)} bp")
    print(f"embedding : shape={vector.shape} dtype={vector.dtype}")
    print(f"first 5   : {vector[:5].round(4).tolist()}")

    if args.batch:
        matrix = model.embed([args.sequence, "GCGCGCGCGCGCGCGCGCGC"])
        print(f"batch     : shape={matrix.shape}")


if __name__ == "__main__":
    main()
