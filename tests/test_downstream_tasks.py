import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

_ROOT = Path(os.environ.get(
    "FUNGIDNA_TEST_WEIGHTS",
    "/path/to/FUNGIDNA_TEST_WEIGHTS",
))
TOKENIZER = Path(os.environ.get("FUNGIDNA_TEST_TOKENIZER", _ROOT / "data/processed/bpe_fungi.model"))

CHECKPOINTS = {
    "unigram": {
        "backbone": _ROOT / "checkpoints/phase2_joint/backbone_final.pt",
        "cds": _ROOT / "checkpoints/extended_finetune_cds_intergenic_v2_50k/fungidna_bpe/full/fold_0/best_model.pt",
        "short_cds": _ROOT / "checkpoints/sorf_v3/sorf_bpe_finetune/best_model.pt",
        "splice_site": _ROOT / "checkpoints/splice_v3/bpe_ft/best_model.pt",
        "bgc_boundary": _ROOT / "checkpoints/bgc_boundary_v2/funbgc10_bpe_ft/best_model.pt",
        "taxonomy_dir": _ROOT / "checkpoints/phase2_joint_eval_final",
    },
    "snt": {
        "backbone": _ROOT / "checkpoints/phase2_joint_single_nt/backbone_final.pt",
    },
}

RANKS = ("phylum", "subphylum", "class", "order", "family")
TASKS = ("cds", "short_cds", "splice_site", "bgc_boundary")
AVAILABLE = TOKENIZER.exists() and all(c["backbone"].exists() for c in CHECKPOINTS.values()) and all(
    CHECKPOINTS["unigram"][key].exists() for key in TASKS + ("taxonomy_dir",)
)
CUDA = torch.cuda.is_available()

SEQ = "ATGGCTAGCTAGCTAGGCTAACCGGTTACGTAGCTAGCATCGATCGATCGTAGCTAGCTAGCTA"


def _random_seq(length, seed):
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(length))


CDS_SEQ = _random_seq(600, 1)
SHORT_CDS_SEQ = _random_seq(240, 2)
SPLICE_WINDOW = ("ACGTTGCA" * 25) + "GT" + ("AAGCTTCG" * 25)[:199]
BGC_WINDOW = _random_seq(10_000, 3)
TAXONOMY_SEQ = _random_seq(15_000, 4)


def _write_weights_yaml() -> str:
    lines = [f"tokenizer: {TOKENIZER}"]
    for variant, c in CHECKPOINTS.items():
        lines.append(f"{variant}:")
        for key in ("backbone",) + TASKS:
            if key in c:
                lines.append(f"  {key}: {c[key]}")
        if "taxonomy_dir" in c:
            for rank in RANKS:
                lines.append(f"  taxonomy_{rank}: {c['taxonomy_dir']}/{rank}/fold1/mlp_best.pt")
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="fungidna_weights_")
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _write_fasta(records) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False)
    for header, seq in records:
        f.write(f">{header}\n{seq}\n")
    f.close()
    return f.name


@unittest.skipUnless(CUDA, "model requires CUDA (flash-attn / mamba-ssm kernels)")
@unittest.skipUnless(AVAILABLE, "real checkpoints not available")
class TestDownstreamTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = _write_weights_yaml()
        os.environ["FUNGIDNA_WEIGHTS_CONFIG"] = cls.config
        cls.fastas = {
            "cds": _write_fasta([("record1", CDS_SEQ), ("seq1", SEQ)]),
            "short_cds": _write_fasta([("record1", SHORT_CDS_SEQ), ("seq1", SEQ)]),
            "splice_site": _write_fasta([("record1", SPLICE_WINDOW), ("seq1", SEQ)]),
            "bgc_boundary": _write_fasta([("record1", BGC_WINDOW), ("seq1", SEQ)]),
            "taxonomy": _write_fasta([("record1", TAXONOMY_SEQ), ("seq1", SEQ)]),
        }
        from fungidna.invoke import run_task

        cls.run_task = staticmethod(run_task)

    @classmethod
    def tearDownClass(cls):
        os.unlink(cls.config)
        for path in cls.fastas.values():
            os.unlink(path)
        os.environ.pop("FUNGIDNA_WEIGHTS_CONFIG", None)

    def _run(self, task, variant, rank="phylum"):
        return self.run_task(file_path=self.fastas[task], task=task, variant=variant, rank=rank)

    def test_cds(self):
        res = self._run("cds", "unigram").results
        pred = res["predictions"][">record1"]
        self.assertIn(pred["label"], ("cds", "intergenic"))
        self.assertGreaterEqual(pred["probability"], 0.0)
        self.assertLessEqual(pred["probability"], 1.0)
        self.assertIn(">seq1", res["skipped"])

    def test_short_cds(self):
        res = self._run("short_cds", "unigram").results
        pred = res["predictions"][">record1"]
        self.assertIn(pred["label"], ("short_cds", "intergenic_orf"))
        self.assertIn(">seq1", res["skipped"])

    def test_splice_site(self):
        res = self._run("splice_site", "unigram").results
        pred = res["predictions"][">record1"]
        self.assertIn(pred["label"], ("donor", "acceptor", "non_site"))
        self.assertAlmostEqual(sum(pred["probabilities"].values()), 1.0, places=3)
        self.assertNotIn(">seq1", res["predictions"])
        self.assertIn(">seq1", res["skipped"])

    def test_bgc_boundary(self):
        res = self._run("bgc_boundary", "unigram").results
        out = res["boundaries"][">record1"]
        self.assertTrue(all(isinstance(out[k], float) for k in ("left_bp", "right_bp")))
        for k in ("left_bp", "right_bp"):
            self.assertTrue(math.isfinite(out[k]))
            self.assertGreater(out[k], -1.0)
        self.assertIn(">seq1", res["skipped"])

    def test_uppercase_variant_matches_lowercase(self):
        lower = self._run("bgc_boundary", "unigram").results["boundaries"][">record1"]
        upper = self._run("bgc_boundary", "UNIGRAM").results["boundaries"][">record1"]
        for k in ("left_bp", "right_bp"):
            self.assertAlmostEqual(lower[k], upper[k], places=3)

    def test_taxonomy_unigram(self):
        res = self._run("taxonomy", "unigram", rank="phylum").results
        windows = res["windows"][">record1"]
        self.assertEqual([(w["start"], w["end"]) for w in windows], [(0, 10_000)])
        self.assertIsInstance(windows[0]["label"], int)
        self.assertIsInstance(windows[0]["label_named"], str)
        self.assertEqual(res["skipped"][">record1"][0]["start"], 10_000)
        self.assertNotIn(">seq1", res["windows"])
        self.assertIn(">seq1", res["skipped"])

    def test_tasks_reject_snt(self):
        from fungidna.invoke import ValidationError

        for task in ("taxonomy",) + TASKS:
            with self.subTest(task=task):
                with self.assertRaises(ValidationError) as cm:
                    self._run(task, "snt")
                self.assertEqual(cm.exception.code, "VARIANT_UNSUPPORTED")

    def test_taxonomy_all_ranks_load(self):
        for rank in RANKS:
            with self.subTest(rank=rank):
                res = self._run("taxonomy", "unigram", rank=rank).results
                self.assertEqual(res["rank"], rank)
                self.assertEqual(len(res["windows"][">record1"]), 1)

    def test_variant_selects_distinct_backbone(self):
        from fungidna.invoke.handlers.base import WeightLoader

        loader = WeightLoader()
        uni = loader.resolve_backbone(variant="unigram")
        snt = loader.resolve_backbone(variant="snt")
        self.assertNotEqual(uni, snt)


if __name__ == "__main__":
    unittest.main()
