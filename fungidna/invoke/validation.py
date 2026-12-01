import os
from pathlib import Path

from .request import StructuredRequest, task_from_string
from .sequence import SUPPORTED_EXTENSIONS, first_record_wellformed
from .tasks import normalize_task


SUPPORTED_VARIANTS = ("unigram", "snt")
SUPPORTED_RANKS = ("phylum", "subphylum", "class", "order", "family")
TASK_VARIANTS = {task: ("unigram",) for task in
                 ("taxonomy", "cds", "short_cds", "splice_site", "bgc_boundary")}


class ValidationError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def check_task_variant(task, variant):
    allowed = TASK_VARIANTS.get(task)
    if allowed is not None and variant not in allowed:
        raise ValidationError(
            "VARIANT_UNSUPPORTED",
            f"task {task!r} is available for the {', '.join(allowed)} variant only",
        )


def normalize_options(variant, rank, task=None):
    name = str(variant if variant is not None else "unigram").strip().lower()
    if name not in SUPPORTED_VARIANTS:
        raise ValidationError(
            "VARIANT_UNSUPPORTED",
            f"unsupported variant {variant!r}; supported: {', '.join(SUPPORTED_VARIANTS)}",
        )
    check_task_variant(task, name)
    if task != "taxonomy":
        return name, "phylum"
    level = str(rank if rank is not None else "phylum").strip().lower()
    if level not in SUPPORTED_RANKS:
        raise ValidationError(
            "RANK_UNSUPPORTED",
            f"unsupported taxonomy rank {rank!r}; supported: {', '.join(SUPPORTED_RANKS)}",
        )
    return name, level


def validate(task_raw, file_path_raw):
    task_name = normalize_task(task_raw)
    if task_name is None:
        raise ValidationError(
            "TASK_UNSUPPORTED",
            f"unsupported or missing task: {task_raw!r}; "
            f"supported: embedding, taxonomy, cds, short_cds, splice_site, bgc_boundary",
        )
    if file_path_raw is None or str(file_path_raw).strip() == "":
        raise ValidationError("MISSING_FILE_PATH", "no file path provided")
    path = Path(str(file_path_raw)).expanduser()
    if not path.exists():
        raise ValidationError("FILE_NOT_FOUND", f"file not found: {path}")
    if not path.is_file():
        raise ValidationError("FILE_NOT_FOUND", f"not a regular file: {path}")
    if not os.access(path, os.R_OK):
        raise ValidationError("FILE_UNREADABLE", f"file not readable: {path}")
    if path.suffix not in SUPPORTED_EXTENSIONS:
        raise ValidationError(
            "UNSUPPORTED_FORMAT",
            f"unsupported extension {path.suffix!r}; supported: .fa .fasta .fq .fastq (uncompressed)",
        )
    if not first_record_wellformed(path):
        raise ValidationError(
            "INVALID_SEQUENCE_FORMAT",
            "first record is not a well-formed FASTA ('>') or FASTQ ('@') record",
        )
    return StructuredRequest(task=task_from_string(task_name), file_path=path.resolve())
