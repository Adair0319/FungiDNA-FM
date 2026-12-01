TAXONOMY_WINDOW_BP = 10_000
TAXONOMY_MAX_N_FRACTION = 0.05

CDS_MIN_BP = 300
CDS_MAX_BP = 5_000
SHORT_CDS_MIN_BP = 129
SHORT_CDS_MAX_BP = 300

SPLICE_WINDOW_BP = 401
_SPLICE_CENTER = SPLICE_WINDOW_BP // 2
_DONOR_MOTIFS = {"GT", "GC"}
_ACCEPTOR_MOTIF = "AG"

BGC_WINDOW_BP = 10_000


def check_length(seq, min_bp, max_bp):
    n = len(seq)
    if n < min_bp or n > max_bp:
        return f"length {n} bp; expected {min_bp:,}-{max_bp:,} bp"
    return None


def check_cds(seq):
    return check_length(seq, CDS_MIN_BP, CDS_MAX_BP)


def check_short_cds(seq):
    return check_length(seq, SHORT_CDS_MIN_BP, SHORT_CDS_MAX_BP)


def check_splice_window(seq):
    if len(seq) != SPLICE_WINDOW_BP:
        return (f"length {len(seq)} bp; expected one {SPLICE_WINDOW_BP} bp window "
                f"centred on the candidate site")
    seq = seq.upper()
    donor_side = seq[_SPLICE_CENTER:_SPLICE_CENTER + 2] in _DONOR_MOTIFS
    acceptor_side = seq[_SPLICE_CENTER - 1:_SPLICE_CENTER + 1] == _ACCEPTOR_MOTIF
    if not (donor_side or acceptor_side):
        return ("no GT/GC at positions 201-202 or AG at positions 200-201 "
                "(canonical sites only)")
    return None


def check_bgc_window(seq):
    if len(seq) != BGC_WINDOW_BP:
        return (f"length {len(seq)} bp; expected one {BGC_WINDOW_BP:,} bp window "
                f"centred on the anchor core gene")
    return None


def taxonomy_windows(seq):
    seq = seq.upper()
    if not seq:
        return [], [{"start": 0, "end": 0, "reason": "empty sequence"}]
    kept, skipped = [], []
    for start in range(0, len(seq), TAXONOMY_WINDOW_BP):
        end = min(start + TAXONOMY_WINDOW_BP, len(seq))
        length = end - start
        if length < TAXONOMY_WINDOW_BP:
            skipped.append({
                "start": start, "end": end,
                "reason": f"window {length} bp; only full {TAXONOMY_WINDOW_BP:,} bp windows are classified",
            })
            continue
        n_fraction = seq.count("N", start, end) / length
        if n_fraction > TAXONOMY_MAX_N_FRACTION:
            skipped.append({
                "start": start, "end": end,
                "reason": f"{n_fraction:.1%} N; windows with more than 5% N are not classified",
            })
            continue
        kept.append((start, end))
    return kept, skipped
