# FungiDNA-FM

A DNA language model pretrained on 734 fungal genomes (39.48 Gb, six phyla).

This repository contains the model definition, the pretraining code and the
inference code for the two released variants.

## Variants

| Variant | Tokenizer | Embedding table | token_type |
|---|---|---|---|
| **FungiDNA-FM-Unigram** | SentencePiece Unigram, 4,096 tokens (≈ 5.6 bp/token) | `bpe_embed` | 0 |
| **FungiDNA-FM-SNT** | single nucleotide A/C/G/T/N | `nt_embed` | 1 |

Both share one backbone: 24 layers of `[Mamba2 × 3, Attention] × 6`, hidden size
768, 12 attention heads × 64 dims, SwiGLU, ~113 M parameters.

## Supported tasks

| Task | Canonical name | Description |
|---|---|---|
| Representation | `embedding` | 768-d vector per sequence |
| Taxonomic classification | `taxonomy` | phylum, subphylum, class, order, family; 10 kb windows |
| CDS / intergenic | `cds` | 300–5,000 bp |
| Short CDS | `short_cds` | 129–300 bp |
| Splice site | `splice_site` | donor / acceptor / non-site, 401 bp windows |
| BGC boundary | `bgc_boundary` | left/right boundary distance in bp, 10 kb windows |

`embedding` is available for both variants. The five downstream tasks use
FungiDNA-FM-Unigram checkpoints only.

Inputs must match the evaluated task inputs. Records or windows that do not are
listed under `skipped` with the reason.

- `taxonomy`: each record is split into non-overlapping 10 kb windows from its
  start, and each window is classified separately. A trailing window shorter
  than 10 kb and windows with more than 5% N are skipped. Window coordinates are
  0-based, end-exclusive.
- `cds`: one sequence of 300–5,000 bp per record.
- `short_cds`: one sequence of 129–300 bp per record.
- `splice_site`: one 401 bp window on the transcript strand per record, centred
  on the candidate site: a donor GT/GC at positions 201–202 or an acceptor AG at
  positions 200–201.
- `bgc_boundary`: one 10 kb window per record, centred on the anchor core gene
  (padded with N where the window extends beyond the sequence). The outputs are
  the distances from the anchor gene to the left and right BGC boundaries.

## Installation

```bash
conda env create -f environment.yml
conda activate fungidna
```

`flash-attn` and `mamba-ssm` are built from source and need a CUDA toolchain
matching your PyTorch build. Training and inference run on GPU.

## Model weights

Download: [FungiDNA-FM-weights.zip](https://cellknowledge.com.cn/FungiDNA-FM-weights.zip).

The archive contains the backbone of each variant and the FungiDNA-FM-Unigram task
checkpoints:

```
tokenizer/bpe_fungi.model
unigram/backbone.pt
unigram/tasks/{cds,short_cds,splice_site,bgc_boundary}/best_model.pt
unigram/tasks/taxonomy/{phylum,subphylum,class,order,family}/mlp_best.pt
snt/backbone.pt
```

Verify the download, then point the loader at it:

```bash
sha256sum -c SHA256SUMS

mkdir -p ~/.config/fungidna
cp configs/weights.example.yaml ~/.config/fungidna/weights.yaml
# edit the paths to point at the files you downloaded
```

Each variant has its own section, so the loader never mixes their weights:

```yaml
tokenizer: /path/to/tokenizer/bpe_fungi.model

unigram:
  backbone: /path/to/unigram/backbone.pt
  cds: /path/to/unigram/tasks/cds/best_model.pt

snt:
  backbone: /path/to/snt/backbone.pt
```

Each task checkpoint is a single fold (taxonomy fold 1, `cds` fold 0, the other
tasks fold 4).

## Quick start

**Task prediction:**

```python
from fungidna.invoke import run_task

report = run_task(file_path="/path/test.fasta", task="cds", variant="unigram")
print(report.to_json())

tax = run_task(file_path="/path/genome.fasta", task="taxonomy",
               variant="unigram", rank="subphylum")
tax.results["windows"]  # {header: [{"start", "end", "label", "label_named"}, ...]}
tax.results["skipped"]  # {header: [{"start", "end", "reason"}, ...]}
```

`variant` (`unigram` or `snt`, case-insensitive) selects the tokenizer, the
`token_type` and the matching backbone. With `snt`, only `embedding` is
supported; the other tasks require `unigram`.

**Terminal:**

```bash
python -m fungidna "embedding of x.fasta using SNT"
python -m fungidna "classify taxonomy at family of genome.fasta"
python -m fungidna "predict splice sites in x.fasta" --variant unigram
```

Runnable scripts: [`examples/embed.py`](examples/embed.py) and
[`examples/predict_tasks.py`](examples/predict_tasks.py).

## Pretraining

Prepare the corpus from a MycoCosm download (one sub-folder of `*.fasta.gz` per
genome), then run the two phases. Each `*-stage1` run stops at the step from
which the next run resumes.

```bash
python scripts/prepare_pretrain_data.py --raw_dir /path/to/mycocosm_download --output_dir data/processed
VARIANT=unigram        bash scripts/train_phase1.sh
VARIANT=unigram-stage1 bash scripts/train_phase2_joint.sh
VARIANT=unigram        bash scripts/train_phase2_joint.sh
VARIANT=snt            bash scripts/train_phase1.sh
VARIANT=snt-stage1     bash scripts/train_phase2_joint.sh
VARIANT=snt            bash scripts/train_phase2_joint.sh
```

The configurations are in `configs/pretrain_phase{1,2}_*.yaml`. The scripts use
8 GPUs by default (`NPROC`); `wandb` logging is used when it is installed.

## Attribution

The StripedMamba backbone is adapted from
[genomic-jamba](https://github.com/suzuki-2001/genomic-jamba) (MIT). See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

[MIT](LICENSE).
