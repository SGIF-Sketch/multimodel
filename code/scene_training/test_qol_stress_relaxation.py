from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import zipfile

import pandas as pd

from train_qol_stress_relaxation import FEATURES, prepare


class QoLStressRelaxationTests(unittest.TestCase):
    def test_prepare_uses_fixed_relaxation_baseline(self) -> None:
        subject = "subject-a"
        eda_rows = []
        for phase, offset in (("relax", 0.0), ("stress", 10.0)):
            for index in range(30):
                eda_rows.append(
                    {
                        "username": subject,
                        "phase": phase,
                        "time_sec": index * 5,
                        "valid_data": True,
                        "activation": 0.0,
                        "scl_avg": 20.0 + offset + index * 0.1,
                    }
                )
        ecg = pd.DataFrame(
            [
                {"username": subject, "phase": "relax", "heart_rate": 60.0},
                {"username": subject, "phase": "stress", "heart_rate": 80.0},
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "qol.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("data/eda.csv", pd.DataFrame(eda_rows).to_csv(index=False))
                archive.writestr("data/ecg.csv", ecg.to_csv(index=False))
            frame = prepare(archive_path)

        self.assertGreater(len(frame), 2)
        self.assertEqual(set(frame.phase), {"relax", "stress"})
        relax = frame[frame.phase.eq("relax")]
        stress = frame[frame.phase.eq("stress")]
        self.assertTrue(relax.hr_delta_baseline.eq(0.0).all())
        self.assertTrue(stress.hr_delta_baseline.eq(20.0).all())
        self.assertGreater(float(stress.gsr_arousal_z.min()), float(relax.gsr_arousal_z.max()))
        self.assertTrue(frame.window_start_seconds.diff().dropna().abs().isin([15.0, 105.0]).all())
        self.assertTrue(set(FEATURES).issubset(frame.columns))


if __name__ == "__main__":
    unittest.main()
