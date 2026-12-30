# Copyright 2026 Ant International, Ant Group. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Batch resume and aggregation must validate the same on-disk results."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from capricorn_models.run_vmoe_imagenette_50 import run_benchmark
from capricorn_models.summarize_vmoe_imagenette import load_result_records
from capricorn_models.vmoe_imagenette import VMOE_TARGETS


class BatchResumeTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.artifacts = Path(root.name) / "artifacts"
        self.runs = Path(root.name) / "runs"
        self.manifest = Path(root.name) / "manifest.json"
        sample = {"id": "one", "class_index": 1, "synset": "sample"}
        self.manifest.write_text(json.dumps({"samples": [sample]}))
        self.logits = np.arange(1000, dtype=np.float32).reshape(1, 1000)
        for route, target in VMOE_TARGETS.items():
            artifact = self.artifacts / route / "one"
            artifact.mkdir(parents=True)
            (artifact / "metadata.json").write_text(
                json.dumps({"sample": sample, "routing_mode": route})
            )
            (artifact / "model.stablehlo.mlir").write_text(
                "spu.capricorn.vmoe_trace. " * 55 + (target + " ") * 2
            )
            np.save(artifact / "expected.npy", self.logits)
        self.token_run = self.runs / "token_choice" / "one"
        self.executed = []
        self.assertTrue(self.run_batch()["success"])
        self.executed.clear()

    def write_outputs(self, artifact, run):
        self.executed.append(artifact.parent.name)
        (run / "run_status.json").write_text(
            json.dumps(
                {"rank0_status": 0, "rank1_status": 0, "artifact_dir": str(artifact)}
            )
        )
        for rank in (0, 1):
            (run / f"rank{rank}.log").write_text(
                f"[VMOE_STAGE] rank={rank} stage=layer\n" * 54
                + f"[VMOE_OPERATOR] rank={rank} operator=add\n" * 350
            )
            np.save(run / f"output_rank{rank}.npy", self.logits)
        return 0

    def run_batch(self):
        return run_benchmark(
            self.manifest, self.artifacts, self.runs, artifact_runner=self.write_outputs
        )

    def load_records(self):
        return load_result_records(
            json.loads(self.manifest.read_text()), self.artifacts, self.runs
        )

    def test_unchanged_runs_are_reused(self):
        self.assertEqual(self.run_batch()["skipped"], 2)
        self.assertEqual(self.executed, [])
        self.assertEqual(len(self.load_records()["token_choice"]), 1)

    def test_changed_rank_is_rejected_then_only_that_job_is_retried(self):
        np.save(self.token_run / "output_rank1.npy", self.logits[:, ::-1])
        with self.assertRaises(ValueError):
            self.load_records()
        progress = self.run_batch()
        self.assertTrue(progress["success"])
        self.assertEqual(progress["skipped"], 1)
        self.assertEqual(self.executed, ["token_choice"])
        record = self.load_records()["token_choice"][0]
        np.testing.assert_array_equal(record["rank0"], record["rank1"])

    def test_changed_matching_outputs_do_not_reuse_old_errors(self):
        # Keep the same top five predictions and shape on both ranks.
        for rank in (0, 1):
            np.save(self.token_run / f"output_rank{rank}.npy", self.logits + 1)
        self.assertEqual(self.run_batch()["skipped"], 1)
        self.assertEqual(self.executed, ["token_choice"])

    def test_changed_reference_invalidates_fidelity_metrics(self):
        expected = self.artifacts / "token_choice" / "one" / "expected.npy"
        np.save(expected, self.logits + 2)
        with self.assertRaises(ValueError):
            self.load_records()
        self.assertEqual(self.run_batch()["skipped"], 1)
        record = self.load_records()["token_choice"][0]
        self.assertEqual(record["summary"]["correctness"]["max_abs_error"], 2.0)

    def test_truncated_output_is_recoverable(self):
        (self.token_run / "output_rank0.npy").write_bytes(b"")
        self.assertEqual(self.run_batch()["skipped"], 1)
        self.assertEqual(self.executed, ["token_choice"])

    def test_failed_status_prevents_aggregation(self):
        (self.token_run / "run_status.json").write_text(
            json.dumps({"rank0_status": 0, "rank1_status": 1})
        )
        with self.assertRaises(ValueError):
            self.load_records()

    def test_changed_log_is_not_masked_by_cached_metrics(self):
        (self.token_run / "rank0.log").write_text("")
        with self.assertRaises(ValueError):
            self.load_records()
        self.assertEqual(self.run_batch()["skipped"], 1)

    def test_incomplete_retry_cannot_reuse_prior_results(self):
        (self.token_run / "summary.json").write_text("{}")
        # The retried runner returns without producing a new status or outputs.
        progress = run_benchmark(
            self.manifest, self.artifacts, self.runs, artifact_runner=lambda *_: 0
        )
        self.assertFalse(progress["success"])
        self.assertEqual(progress["completed"], 1)

    def test_valid_legacy_summary_is_checked_without_rerunning_inference(self):
        summary_path = self.token_run / "summary.json"
        legacy = json.loads(summary_path.read_text())
        legacy.pop("source_sha256", None)
        summary_path.write_text(json.dumps(legacy))
        self.load_records()
        self.assertEqual(json.loads(summary_path.read_text()), legacy)
        self.assertEqual(self.run_batch()["skipped"], 2)
        self.assertEqual(self.executed, [])
        self.assertIn("source_sha256", json.loads(summary_path.read_text()))

    def test_stale_legacy_summary_is_not_upgraded(self):
        summary_path = self.token_run / "summary.json"
        legacy = json.loads(summary_path.read_text())
        legacy.pop("source_sha256", None)
        summary_path.write_text(json.dumps(legacy))
        np.save(
            self.artifacts / "token_choice" / "one" / "expected.npy", self.logits + 3
        )
        with self.assertRaises(ValueError):
            self.load_records()
        self.assertEqual(self.run_batch()["skipped"], 1)
        self.assertEqual(self.executed, ["token_choice"])

    def test_invalid_summary_section_does_not_abort_batch(self):
        path = self.token_run / "summary.json"
        cached = json.loads(path.read_text())
        cached["instrumentation"] = None
        path.write_text(json.dumps(cached))
        self.assertEqual(self.run_batch()["skipped"], 1)
        self.assertEqual(self.executed, ["token_choice"])

    def test_retry_cannot_inherit_profiling_logs(self):
        (self.token_run / "summary.json").write_text("{}")

        def write_without_logs(artifact, run):
            (run / "run_status.json").write_text(
                json.dumps({"rank0_status": 0, "rank1_status": 0})
            )
            for rank in (0, 1):
                np.save(run / f"output_rank{rank}.npy", self.logits)

            return 0

        progress = run_benchmark(
            self.manifest, self.artifacts, self.runs, artifact_runner=write_without_logs
        )
        self.assertFalse(progress["success"])
        self.assertEqual(progress["completed"], 1)

    def test_missing_reference_preserves_existing_outputs(self):
        expected = self.artifacts / "token_choice" / "one" / "expected.npy"
        expected.unlink()
        progress = run_benchmark(
            self.manifest, self.artifacts, self.runs, artifact_runner=lambda *_: 1
        )
        self.assertFalse(progress["success"])
        np.save(expected, self.logits)
        self.assertEqual(self.run_batch()["skipped"], 2)
