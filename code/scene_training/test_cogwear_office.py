from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from train_cogwear_office import EEG_FEATURES, EEG_WRIST_FEATURES, prepare


def _signals(seconds: int, sampling_rate: int, alpha: float, beta: float) -> pd.DataFrame:
    elapsed = np.arange(seconds * sampling_rate, dtype=np.float64) / sampling_rate
    data = {}
    for index, name in enumerate(("AF7", "AF8", "TP9", "TP10")):
        phase = index * 0.2
        data[f"RAW_{name}"] = (
            alpha * np.sin(2 * np.pi * 10.0 * elapsed + phase)
            + beta * np.sin(2 * np.pi * 20.0 * elapsed + phase)
        )
    data.update(
        {
            "HeadBandOn": 1.0,
            "HSI_AF7": 1.0,
            "HSI_AF8": 1.0,
            "HSI_TP9": 1.0,
            "HSI_TP10": 1.0,
            "time": 1_000.0 + elapsed,
        }
    )
    return pd.DataFrame(data)


def _eda(seconds: int, offset: float) -> pd.DataFrame:
    elapsed = np.arange(seconds * 4, dtype=np.float64) / 4.0
    return pd.DataFrame(
        {"eda": offset + 0.02 * np.sin(elapsed), "time": 1_000.0 + elapsed}
    )


def _bvp(seconds: int, rate_hz: float) -> pd.DataFrame:
    elapsed = np.arange(seconds * 64, dtype=np.float64) / 64.0
    signal = 10.0 * np.sin(2 * np.pi * rate_hz * elapsed)
    return pd.DataFrame({"bvp": signal, "time": 1_000.0 + elapsed})


class CogWearOfficeTests(unittest.TestCase):
    def test_prepare_uses_raw_four_channel_features_and_fixed_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "cogwear.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for condition, alpha, beta, eda, heart_rate in (
                    ("baseline", 20.0, 3.0, 1.0, 1.0),
                    ("cognitive_load", 3.0, 20.0, 2.0, 1.5),
                ):
                    root = f"dataset/pilot/0/{condition}"
                    archive.writestr(
                        f"{root}/muse_eeg.csv",
                        _signals(90, 128, alpha, beta).to_csv(index=False),
                    )
                    archive.writestr(
                        f"{root}/empatica_eda.csv",
                        _eda(90, eda).to_csv(index=False),
                    )
                    archive.writestr(
                        f"{root}/empatica_bvp.csv",
                        _bvp(90, heart_rate).to_csv(index=False),
                    )
            frame = prepare(archive_path)

        self.assertEqual(set(frame.label), {"baseline", "cognitive_load"})
        self.assertEqual(set(frame.subject), {"pilot:0"})
        self.assertTrue(set(EEG_FEATURES + EEG_WRIST_FEATURES).issubset(frame.columns))
        baseline = frame[frame.label.eq("baseline")]
        load = frame[frame.label.eq("cognitive_load")]
        self.assertGreater(
            float(load.eeg_engagement_index_delta_baseline.mean()),
            float(baseline.eeg_engagement_index_delta_baseline.mean()),
        )
        self.assertGreater(float(load.gsr_arousal_z.mean()), float(baseline.gsr_arousal_z.mean()))
        self.assertGreater(
            float(load.hr_delta_baseline.mean()),
            float(baseline.hr_delta_baseline.mean()),
        )


if __name__ == "__main__":
    unittest.main()
