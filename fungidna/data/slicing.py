from pathlib import Path
from typing import Iterator
import numpy as np

from fungidna.data.qc_filter import _read_fasta


def slice_windows_interleaved(
    fasta_path: str,
    window_size: int,
    stride: int,
    rng: np.random.Generator,
    max_n_frac: float = 0.05,
) -> Iterator[str]:
    contigs = [(header, seq) for header, seq in _read_fasta(fasta_path)
               if len(seq) >= window_size]

    if not contigs:
        return

    all_starts = []
    for cid, seq in contigs:
        starts = list(range(0, len(seq) - window_size + 1, stride))
        rng.shuffle(starts)
        all_starts.append((cid, seq, starts, 0))

    active = list(range(len(all_starts)))
    while active:
        rng.shuffle(active)
        next_active = []
        for idx in active:
            cid, seq, starts, cursor = all_starts[idx]
            if cursor >= len(starts):
                continue
            start = starts[cursor]
            all_starts[idx] = (cid, seq, starts, cursor + 1)
            next_active.append(idx)
            window = seq[start:start + window_size]
            if window.count("N") / len(window) <= max_n_frac:
                yield window
        active = next_active


def build_window_index(
    filtered_fasta_dir: str,
    window_size: int,
    stride: int,
    max_n_frac: float = 0.05,
) -> list[dict]:
    base = Path(filtered_fasta_dir)
    fasta_files = sorted(base.glob("*.fasta"))
    genome_ids = sorted([f.stem for f in fasta_files])
    genome_to_idx = {gid: i for i, gid in enumerate(genome_ids)}

    index = []
    for fasta_path in fasta_files:
        genome_id = fasta_path.stem
        species_idx = genome_to_idx[genome_id]
        for header, seq in _read_fasta(str(fasta_path)):
            if len(seq) < window_size:
                continue
            for start in range(0, len(seq) - window_size + 1, stride):
                window = seq[start:start + window_size]
                if window.count("N") / len(window) > max_n_frac:
                    continue
                index.append({
                    "fasta_path": str(fasta_path),
                    "start": start,
                    "genome_id": genome_id,
                    "species_idx": species_idx,
                })
    return index
