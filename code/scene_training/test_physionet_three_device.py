"""Deterministic tests for the PhysioNet three-device preparation path."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile
import zlib

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_physionet_three_device import SOURCE_ROWS, _reduce_member  # noqa: E402
from train_physionet_three_device import (  # noqa: E402
    _balanced_per_subject,
    gaze_stability_direction,
    infer_working_start,
    prepare,
)


class PhysioNetThreeDeviceTests(unittest.TestCase):
    def test_remote_member_reduction_keeps_only_portable_rows(self) -> None:
        lines = []
        for row in range(1, 75):
            values = np.arange(12, dtype=float) + row * 100
            lines.append(",".join(str(value) for value in values))
        raw = ("\n".join(lines) + "\n").encode("ascii")
        compressor = zlib.compressobj(level=6, wbits=-zlib.MAX_WBITS)
        compressed = compressor.compress(raw) + compressor.flush()
        info = zipfile.ZipInfo("p01.csv")
        info.compress_type = zipfile.ZIP_DEFLATED
        info.file_size = len(raw)
        info.compress_size = len(compressed)
        info.CRC = zlib.crc32(raw) & 0xFFFFFFFF
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "p01.deflate"
            output = root / "p01.npz"
            source.write_bytes(compressed)
            _reduce_member(info, source, output)
            with np.load(output) as reduced:
                self.assertEqual(set(reduced.files), set(SOURCE_ROWS.values()))
                self.assertTrue(np.array_equal(reduced["eeg_af3"], np.arange(12) + 3400))
                self.assertTrue(np.array_equal(reduced["event"], np.arange(12) + 7400))

    def test_working_start_prefers_synchronized_timestamp(self) -> None:
        tag = 1_700_000_000.0
        timestamp = tag - 60.0 + np.arange(250 * 120) / 250.0
        event = np.zeros_like(timestamp)
        index, method = infer_working_start(timestamp, event, tag)
        self.assertEqual(index, 250 * 60)
        self.assertIn("timestamp", method)

    def test_working_start_uses_near_start_event(self) -> None:
        event = np.zeros(250 * 1900)
        event[250 * 60 : 250 * 60 + 10] = 1.0
        index, method = infer_working_start(np.full(len(event), np.nan), event, 1.0)
        self.assertEqual(index, 250 * 60)
        self.assertIn("event", method)

    def test_working_start_recognizes_phase_sequence_after_long_setup(self) -> None:
        event = np.zeros(250 * 2100)
        for second in (220, 580, 940, 1300, 1660):
            event[250 * second : 250 * second + 10] = 1.0
        index, method = infer_working_start(np.full(len(event), np.nan), event, 1.0)
        self.assertEqual(index, 250 * 220)
        self.assertIn("phase sequence", method)

    def test_gaze_stability_is_coarse_and_bounded(self) -> None:
        rng = np.random.default_rng(20260716)
        stable = gaze_stability_direction(
            rng.normal(0.0, 0.01, 1000), rng.normal(0.0, 0.01, 1000)
        )
        dispersed = gaze_stability_direction(
            rng.normal(0.0, 0.3, 1000), rng.normal(0.0, 0.3, 1000)
        )
        self.assertIsNotNone(stable)
        self.assertIsNotNone(dispersed)
        self.assertGreater(stable, dispersed)
        self.assertGreaterEqual(dispersed, 0.2)
        self.assertLessEqual(stable, 0.98)

    def test_zero_gaze_vectors_are_missing_not_perfectly_stable(self) -> None:
        x = np.zeros(1000)
        y = np.zeros(1000)
        x[:100] = 0.1
        y[:100] = -0.1
        self.assertIsNone(gaze_stability_direction(x, y))

    def test_balancing_is_within_subject(self) -> None:
        frame = pd.DataFrame(
            {
                "subject": ["p01"] * 5 + ["p02"] * 7,
                "label": ["a", "a", "a", "b", "b"]
                + ["a", "a", "b", "b", "b", "b", "b"],
                "offset_seconds": list(range(12)),
            }
        )
        balanced = _balanced_per_subject(frame, "label")
        counts = balanced.groupby(["subject", "label"]).size().unstack()
        self.assertTrue((counts["a"] == counts["b"]).all())
        p02_b = balanced[
            balanced.subject.eq("p02") & balanced.label.eq("b")
        ].sort_values("offset_seconds")
        self.assertEqual(p02_b.offset_seconds.tolist(), [7, 11])

    def test_feature_cache_is_invalidated_when_source_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            neuro_root = root / "neuro"
            ppg_root = root / "ppg"
            ppg_dir = ppg_root / "p01"
            neuro_root.mkdir()
            ppg_dir.mkdir(parents=True)
            neuro = neuro_root / "p01.npz"
            neuro.write_bytes(b"version-1")
            for name in ("tags.csv", "EDA.csv", "HR.csv", "ACC.csv"):
                (ppg_dir / name).write_text("1\n", encoding="utf-8")
            cache = root / "features.pkl"
            rows = [{"subject": "p01", "phase": "working"}]
            with mock.patch(
                "train_physionet_three_device.build_subject_windows",
                return_value=rows,
            ) as build:
                prepare(neuro_root, ppg_root, cache, 20, 10)
                prepare(neuro_root, ppg_root, cache, 20, 10)
                self.assertEqual(build.call_count, 1)
                neuro.write_bytes(b"version-2-is-different")
                prepare(neuro_root, ppg_root, cache, 20, 10)
                self.assertEqual(build.call_count, 2)


if __name__ == "__main__":
    unittest.main()
