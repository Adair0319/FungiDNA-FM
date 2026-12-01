
CANONICAL_TASKS = (
    "embedding",
    "taxonomy",
    "cds",
    "short_cds",
    "splice_site",
    "bgc_boundary",
)

_TASK_ALIASES = {
    "embedding": "embedding",
    "embeddings": "embedding",
    "representation": "embedding",
    "representations": "embedding",
    "taxonomy": "taxonomy",
    "taxonomic classification": "taxonomy",
    "classification": "taxonomy",
    "cds": "cds",
    "short_cds": "short_cds",
    "short cds": "short_cds",
    "short-cds": "short_cds",
    "splice_site": "splice_site",
    "splice site": "splice_site",
    "splice sites": "splice_site",
    "splice-site": "splice_site",
    "splice": "splice_site",
    "bgc_boundary": "bgc_boundary",
    "bgc boundary": "bgc_boundary",
    "BGC boundary": "bgc_boundary",
    "bgc": "bgc_boundary",
}


def normalize_task(raw):
    if raw is None:
        return None
    key = " ".join(str(raw).strip().lower().split())
    return _TASK_ALIASES.get(key)


TASK_ALIASES = _TASK_ALIASES
