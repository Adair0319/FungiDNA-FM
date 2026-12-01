import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fungidna.invoke import run_task
from fungidna.invoke.inputs import (
    check_bgc_window,
    check_cds,
    check_short_cds,
    check_splice_window,
    taxonomy_windows,
)
from fungidna.invoke.validation import ValidationError, normalize_options


class TestLengthChecks(unittest.TestCase):
    def test_cds_range(self):
        self.assertIsNotNone(check_cds("A" * 299))
        self.assertIsNone(check_cds("A" * 300))
        self.assertIsNone(check_cds("A" * 5_000))
        self.assertIsNotNone(check_cds("A" * 5_001))
        self.assertIsNotNone(check_cds(""))

    def test_short_cds_range(self):
        self.assertIsNotNone(check_short_cds("A" * 128))
        self.assertIsNone(check_short_cds("A" * 129))
        self.assertIsNone(check_short_cds("A" * 300))
        self.assertIsNotNone(check_short_cds("A" * 301))

    def test_bgc_window_length(self):
        self.assertIsNone(check_bgc_window("A" * 10_000))
        self.assertIsNotNone(check_bgc_window("A" * 9_999))
        self.assertIsNotNone(check_bgc_window("A" * 20_000))


class TestSpliceWindow(unittest.TestCase):
    def _window(self, centre):
        return "A" * 199 + centre + "A" * (401 - 199 - len(centre))

    def test_donor_and_acceptor_motifs(self):
        self.assertIsNone(check_splice_window("A" * 200 + "GT" + "A" * 199))
        self.assertIsNone(check_splice_window("A" * 200 + "gc" + "A" * 199))
        self.assertIsNone(check_splice_window(self._window("AG")))

    def test_rejects_missing_motif_and_wrong_length(self):
        self.assertIsNotNone(check_splice_window("A" * 401))
        self.assertIsNotNone(check_splice_window("A" * 200 + "GT" + "A" * 198))
        self.assertIsNotNone(check_splice_window("A" * 200 + "GT" + "A" * 200))


class TestTaxonomyWindows(unittest.TestCase):
    def test_full_windows_only(self):
        kept, skipped = taxonomy_windows("A" * 25_000)
        self.assertEqual(kept, [(0, 10_000), (10_000, 20_000)])
        self.assertEqual([(s["start"], s["end"]) for s in skipped], [(20_000, 25_000)])

    def test_short_record_is_skipped(self):
        kept, skipped = taxonomy_windows("A" * 64)
        self.assertEqual(kept, [])
        self.assertEqual(len(skipped), 1)

    def test_n_fraction_threshold(self):
        at_limit = "N" * 500 + "A" * 9_500
        over_limit = "n" * 501 + "A" * 9_499
        kept, skipped = taxonomy_windows(at_limit + over_limit)
        self.assertEqual(kept, [(0, 10_000)])
        self.assertEqual([(s["start"], s["end"]) for s in skipped], [(10_000, 20_000)])

    def test_empty_sequence(self):
        kept, skipped = taxonomy_windows("")
        self.assertEqual(kept, [])
        self.assertEqual(skipped[0]["reason"], "empty sequence")


class TestNormalizeOptions(unittest.TestCase):
    def test_variant_is_case_insensitive(self):
        self.assertEqual(normalize_options("SNT", None, task="embedding")[0], "snt")
        self.assertEqual(normalize_options(" Unigram ", None, task="cds")[0], "unigram")

    def test_unknown_variant_is_rejected(self):
        with self.assertRaises(ValidationError) as cm:
            normalize_options("bpe", None, task="cds")
        self.assertEqual(cm.exception.code, "VARIANT_UNSUPPORTED")

    def test_rank_only_checked_for_taxonomy(self):
        self.assertEqual(normalize_options("unigram", "FAMILY", task="taxonomy"), ("unigram", "family"))
        self.assertEqual(normalize_options("snt", "genus", task="embedding"), ("snt", "phylum"))
        with self.assertRaises(ValidationError) as cm:
            normalize_options("unigram", "genus", task="taxonomy")
        self.assertEqual(cm.exception.code, "RANK_UNSUPPORTED")

    def test_downstream_tasks_are_unigram_only(self):
        for task in ("taxonomy", "cds", "short_cds", "splice_site", "bgc_boundary"):
            with self.subTest(task=task):
                with self.assertRaises(ValidationError) as cm:
                    normalize_options("SNT", "phylum", task=task)
                self.assertEqual(cm.exception.code, "VARIANT_UNSUPPORTED")
                self.assertEqual(normalize_options("unigram", None, task=task)[0], "unigram")
        self.assertEqual(normalize_options("snt", None, task="embedding")[0], "snt")


class TestRunTaskOptions(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False)
        f.write(">s\nACGT\n")
        f.close()
        self.fasta = f.name

    def tearDown(self):
        os.unlink(self.fasta)

    def test_unknown_variant_fails_before_loading_weights(self):
        with self.assertRaises(ValidationError) as cm:
            run_task(file_path=self.fasta, task="cds", variant="bpe")
        self.assertEqual(cm.exception.code, "VARIANT_UNSUPPORTED")

    def test_snt_tasks_fail_before_loading_weights(self):
        for task in ("taxonomy", "cds", "short_cds", "splice_site", "bgc_boundary"):
            with self.subTest(task=task):
                with self.assertRaises(ValidationError) as cm:
                    run_task(file_path=self.fasta, task=task, variant="snt")
                self.assertEqual(cm.exception.code, "VARIANT_UNSUPPORTED")

    def test_unknown_rank_fails_before_loading_weights(self):
        with self.assertRaises(ValidationError) as cm:
            run_task(file_path=self.fasta, task="taxonomy", rank="genus")
        self.assertEqual(cm.exception.code, "RANK_UNSUPPORTED")


if __name__ == "__main__":
    unittest.main()
