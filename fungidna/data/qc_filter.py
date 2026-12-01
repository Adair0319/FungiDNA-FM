import gzip
from pathlib import Path
from typing import Iterator


def _read_fasta_gz(filepath: str) -> Iterator[tuple[str, str]]:
    with gzip.open(filepath, "rt") as f:
        header = None
        seq_parts = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield (header, "".join(seq_parts))
                header = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line.upper())
        if header is not None:
            yield (header, "".join(seq_parts))


def filter_contigs(
    fasta_dir: str,
    output_dir: str,
    min_length: int = 5000,
    max_n_frac: float = 0.10,
) -> dict[str, int]:
    base = Path(fasta_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    genome_totals = {}

    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue
        genome_id = folder.name
        kept_records = []
        for gz_file in folder.glob("*.fasta.gz"):
            for header, seq in _read_fasta_gz(str(gz_file)):
                n_frac = seq.count("N") / len(seq) if len(seq) > 0 else 1.0
                if len(seq) >= min_length and n_frac <= max_n_frac:
                    kept_records.append((header, seq))

        if kept_records:
            out_path = out / f"{genome_id}.fasta"
            with open(out_path, "w") as f:
                for header, seq in kept_records:
                    f.write(f">{header}\n")
                    for i in range(0, len(seq), 80):
                        f.write(seq[i:i + 80] + "\n")
            genome_totals[genome_id] = sum(len(s) for _, s in kept_records)

    return genome_totals


def collect_long_contigs(
    filtered_dir: str,
    min_length: int = 50000,
) -> dict[str, list[tuple[str, str]]]:
    result = {}
    for fasta_path in Path(filtered_dir).glob("*.fasta"):
        genome_id = fasta_path.stem
        long_contigs = []
        for header, seq in _read_fasta(str(fasta_path)):
            if len(seq) >= min_length:
                long_contigs.append((header, seq))
        if long_contigs:
            result[genome_id] = long_contigs
    return result


def _read_fasta(filepath: str) -> Iterator[tuple[str, str]]:
    with open(filepath) as f:
        header = None
        seq_parts = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield (header, "".join(seq_parts))
                header = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line.upper())
        if header is not None:
            yield (header, "".join(seq_parts))
