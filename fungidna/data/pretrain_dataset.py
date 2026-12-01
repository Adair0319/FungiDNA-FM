from pathlib import Path
import torch
import numpy as np
from torch.utils.data import IterableDataset, Dataset, Sampler

from fungidna.data.tokenizer import DualTokenizer, MASK_ID, PAD_ID, NT_VOCAB_SIZE
from fungidna.data.qc_filter import _read_fasta
from fungidna.data.slicing import slice_windows_interleaved, build_window_index


class Phase1MLMDataset(IterableDataset):

    def __init__(
        self,
        filtered_fasta_dir: str,
        tokenizer: DualTokenizer,
        window_sizes: list = None,
        stride_fraction: float = 0.25,
        mask_rate: float = 0.15,
        span_mask_fraction: float = 0.30,
        span_lambda: float = 3.0,
        max_span_len: int = 10,
        shuffle_buffer_size: int = 8000,
        seed: int = 42,
        token_type: int = 0,
    ):
        self.fasta_dir = Path(filtered_fasta_dir)
        self.tokenizer = tokenizer
        self.token_type = int(token_type)
        self.vocab_size = (NT_VOCAB_SIZE if self.token_type == 1
                           else tokenizer.bpe_vocab_size)
        self.window_sizes = window_sizes or [1024, 2048, 4096]
        self.stride_fraction = stride_fraction
        self.mask_rate = mask_rate
        self.span_mask_fraction = span_mask_fraction
        self.span_lambda = span_lambda
        self.max_span_len = max_span_len
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.fasta_files = sorted(self.fasta_dir.glob("*.fasta"))
        if not self.fasta_files:
            raise FileNotFoundError(f"No .fasta files found in {filtered_fasta_dir}")

    def _mask_tokens(self, token_ids: torch.Tensor, rng: np.random.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_span_masking(
            token_ids, self.mask_rate, self.span_mask_fraction,
            span_lambda=self.span_lambda, max_span_len=self.max_span_len,
            vocab_size=self.vocab_size, rng=rng,
        )

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            per_worker = max(1, len(self.fasta_files) // worker_info.num_workers)
            start = worker_info.id * per_worker
            end = start + per_worker if worker_info.id < worker_info.num_workers - 1 else len(self.fasta_files)
            my_files = self.fasta_files[start:end]
            rng = np.random.default_rng(self.seed + worker_info.id)
        else:
            my_files = self.fasta_files

        buffer = []
        file_order = rng.permutation(len(my_files))

        for file_idx in file_order:
            fasta_path = str(my_files[file_idx])
            window_size = int(rng.choice(self.window_sizes))
            stride = max(1, int(window_size * self.stride_fraction))

            window_iter = slice_windows_interleaved(fasta_path, window_size, stride, rng)

            for window in window_iter:
                if self.token_type == 1:
                    encoded = self.tokenizer.encode_single_nt(window, add_cls=False)
                else:
                    encoded = self.tokenizer.encode_bpe(window, add_cls=False)
                token_ids = torch.tensor(encoded, dtype=torch.long)
                if len(token_ids) < 10:
                    continue
                masked_ids, labels = self._mask_tokens(token_ids, rng=rng)

                buffer.append({"input_ids": masked_ids, "labels": labels})

                if len(buffer) >= self.shuffle_buffer_size:
                    perm = rng.permutation(len(buffer))
                    for idx in perm:
                        yield buffer[idx]
                    buffer = []

        if buffer:
            perm = rng.permutation(len(buffer))
            for idx in perm:
                yield buffer[idx]


def apply_span_masking(
    token_ids: torch.Tensor,
    mask_rate: float,
    span_mask_fraction: float,
    span_lambda: float = 3.0,
    max_span_len: int = 10,
    vocab_size: int = 4096,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(token_ids)
    labels = torch.full((n,), -100, dtype=torch.long)
    num_to_mask = max(1, int(n * mask_rate))
    num_span_mask = max(1, int(num_to_mask * span_mask_fraction))
    num_independent = num_to_mask - num_span_mask

    _geometric = (lambda p: rng.geometric(p)) if rng is not None else (lambda p: np.random.geometric(p))

    mask_set = set()
    i = 0
    while len(mask_set) < num_span_mask and i < n:
        span_len = min(_geometric(1.0 / span_lambda), max_span_len)
        span_len = min(span_len, n - i, num_span_mask - len(mask_set))
        for j in range(i, min(i + span_len, n)):
            mask_set.add(j)
        i += span_len + _geometric(1.0 / span_lambda)

    remaining = sorted(set(range(n)) - mask_set)
    if remaining and num_independent > 0:
        if rng is not None:
            chosen = rng.choice(remaining, size=min(num_independent, len(remaining)), replace=False)
        else:
            chosen = np.random.choice(remaining, size=min(num_independent, len(remaining)), replace=False)
        for c in chosen:
            mask_set.add(c)

    masked_ids = token_ids.clone()
    for pos in mask_set:
        labels[pos] = token_ids[pos]
        if rng is not None:
            rand = rng.uniform()
        else:
            rand = torch.rand(1).item()
        if rand < 0.80:
            masked_ids[pos] = MASK_ID
        elif rand < 0.90:
            if rng is not None:
                masked_ids[pos] = int(rng.integers(5, vocab_size, size=1)[0])
            else:
                masked_ids[pos] = torch.randint(5, vocab_size, (1,)).item()

    return masked_ids, labels


class Phase2JointDataset(Dataset):

    def __init__(
        self,
        filtered_fasta_dir: str,
        tokenizer: DualTokenizer,
        window_size: int = 8192,
        stride: int = 8192,
        max_seq_len: int = 4096,
        seed: int = 42,
        token_type: int = 0,
    ):
        self.fasta_dir = Path(filtered_fasta_dir)
        self.tokenizer = tokenizer
        self.token_type = int(token_type)
        self.vocab_size = (NT_VOCAB_SIZE if self.token_type == 1
                           else tokenizer.bpe_vocab_size)
        self.window_size = window_size
        self.stride = stride
        self.max_seq_len = max_seq_len
        self.seed = seed

        self.index = build_window_index(filtered_fasta_dir, window_size, stride)
        if not self.index:
            raise RuntimeError(f"No valid windows found in {filtered_fasta_dir}")

        self.species_to_indices: dict[int, list[int]] = {}
        for i, entry in enumerate(self.index):
            sp = entry["species_idx"]
            if sp not in self.species_to_indices:
                self.species_to_indices[sp] = []
            self.species_to_indices[sp].append(i)

        self.num_species = len(self.species_to_indices)
        self._contig_cache: dict[str, list[tuple[str, str]]] = {}
        print(f"Phase2JointDataset: {len(self.index)} windows across {self.num_species} species, "
              f"window={window_size}bp, max_seq_len={max_seq_len} tokens")

    def __len__(self) -> int:
        return len(self.index)

    def _get_contigs(self, fasta_path: str) -> list[tuple[str, str]]:
        if fasta_path not in self._contig_cache:
            contigs = list(_read_fasta(fasta_path))
            if not contigs:
                raise RuntimeError(f"No contigs found in {fasta_path}")
            self._contig_cache[fasta_path] = contigs
        return self._contig_cache[fasta_path]

    def __getitem__(self, idx: int) -> dict:
        entry = self.index[idx]
        fasta_path = entry["fasta_path"]
        start = entry["start"]
        species_idx = entry["species_idx"]

        contigs = self._get_contigs(fasta_path)
        window = None
        for header, seq in contigs:
            if len(seq) >= start + self.window_size:
                window = seq[start:start + self.window_size]
                break
        if window is None:
            raise RuntimeError(
                f"No contig long enough in {fasta_path} for start={start}, "
                f"window_size={self.window_size}. Contig lengths: "
                f"{[len(s) for _, s in contigs]}"
            )

        if self.token_type == 1:
            token_ids = self.tokenizer.encode_single_nt(window, add_cls=False)
        else:
            token_ids = self.tokenizer.encode_bpe(window, add_cls=False)
        token_ids = token_ids[:self.max_seq_len]

        clean_ids = torch.full((self.max_seq_len,), PAD_ID, dtype=torch.long)
        clean_ids[:len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)

        return {
            "clean_ids": clean_ids,
            "species_idx": species_idx,
            "vocab_size": self.vocab_size,
        }


class NKBatchSampler(Sampler):

    def __init__(self, species_to_indices: dict, n_species: int = 8,
                 k_per_species: int = 4, seed: int = 42):
        self.species_to_indices = species_to_indices
        self.species_list = sorted(species_to_indices.keys())
        self.n_species = n_species
        self.k = k_per_species
        self.seed = seed
        if len(self.species_list) < n_species:
            raise ValueError(f"Only {len(self.species_list)} species available, need {n_species}")

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n_batches = 100000
        for _ in range(n_batches):
            chosen_species = rng.choice(self.species_list, size=self.n_species, replace=False)
            batch_indices = []
            for sp in chosen_species:
                pool = self.species_to_indices[sp]
                if len(pool) < self.k:
                    sampled = rng.choice(pool, size=self.k, replace=True).tolist()
                else:
                    sampled = rng.choice(pool, size=self.k, replace=False).tolist()
                batch_indices.extend(sampled)
            rng.shuffle(batch_indices)
            yield batch_indices

    def __len__(self):
        return 100000


def phase2_collate_fn(batch: list[dict], rng: np.random.Generator | None = None) -> dict:
    clean_ids = torch.stack([item["clean_ids"] for item in batch])
    species_labels = torch.tensor([item["species_idx"] for item in batch], dtype=torch.long)

    masked_ids_list = []
    labels_list = []
    for i in range(len(batch)):
        tok_ids = batch[i]["clean_ids"]
        real_len = (tok_ids != PAD_ID).sum().item()
        masked, lbls = apply_span_masking(tok_ids[:real_len], mask_rate=0.15, span_mask_fraction=0.30,
                                  vocab_size=batch[i].get("vocab_size", 4096), rng=rng)
        masked_padded = torch.full_like(tok_ids, PAD_ID)
        masked_padded[:real_len] = masked
        labels_padded = torch.full_like(tok_ids, -100)
        labels_padded[:real_len] = lbls
        masked_ids_list.append(masked_padded)
        labels_list.append(labels_padded)

    masked_ids = torch.stack(masked_ids_list)
    mlm_labels = torch.stack(labels_list)

    attention_mask = (masked_ids != PAD_ID).to(dtype=torch.long)

    return {
        "input_ids": masked_ids,
        "mlm_labels": mlm_labels,
        "species_labels": species_labels,
        "attention_mask": attention_mask,
    }
