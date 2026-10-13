import sys
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import screen_top_gaze_collector as collector


class ScreenTopGazeCollectorTests(unittest.TestCase):
    def test_default_schedule_has_requested_target_totals_and_both_head_modes(self):
        schedule = collector.build_schedule()
        summary = collector.schedule_summary(schedule)

        self.assertEqual(summary["total_trials"], sum(collector.DEFAULT_TARGET_TOTALS.values()))
        self.assertEqual(summary["per_target"], collector.DEFAULT_TARGET_TOTALS)
        for target in collector.TARGETS:
            counts = summary["per_target_head_mode"][target.name]
            self.assertGreater(counts[collector.HEAD_STABLE], 0)
            self.assertGreater(counts[collector.HEAD_NATURAL], 0)

    def test_schedule_keeps_modes_in_blocks_and_avoids_adjacent_duplicate_targets(self):
        schedule = collector.build_schedule(seed=11)
        modes = [item.head_mode for item in schedule]

        first_natural = modes.index(collector.HEAD_NATURAL)
        self.assertTrue(all(mode == collector.HEAD_STABLE for mode in modes[:first_natural]))
        self.assertTrue(all(mode == collector.HEAD_NATURAL for mode in modes[first_natural:]))
        self.assertTrue(all(left.target.name != right.target.name for left, right in zip(schedule, schedule[1:])))

    def test_training_context_uses_historical_reader_compatible_fields(self):
        spec = collector.build_schedule()[0]
        context = collector.make_context("test", 1, 2, 3, spec, 123.5)

        self.assertEqual(context["phase"], "test")
        self.assertEqual(context["round"], 1)
        self.assertEqual(context["target"], spec.target.name)
        self.assertEqual(context["target_x"], spec.target.x)
        self.assertEqual(context["target_y"], spec.target.y)
        self.assertIn(context["head_mode"], {collector.HEAD_STABLE, collector.HEAD_NATURAL})
        self.assertEqual(context["camera_position"], "screen_top_center")
        self.assertEqual(context["window_started_at"], 123.5)


if __name__ == "__main__":
    unittest.main()
