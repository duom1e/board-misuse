"""CPU-only tests for source-age, queue replacement, cut and overlap invariants."""
import unittest

from async_policy import replay_async


BOX = [5, 5, 50, 50]
MOVED = [60, 60, 100, 100]


def capture(frame, time, *, boxes=None, shot="a", label=None, seconds=0., ready=None):
    row = {"frame": frame, "time_s": time, "shot": shot, "boxes": [BOX] if boxes is None else boxes}
    if label is not None:
        row["job"] = {"box": BOX, "seconds": seconds, "label": label}
    if ready is not None:
        row["ready_s"] = ready
    return row


class PolicyTest(unittest.TestCase):
    def test_only_freshest_pending_and_source_time_preserved(self):
        result = replay_async([
            capture(0, 0., label="held", seconds=.60),
            capture(1, .10, label="board", seconds=.05),
            capture(2, .20, label="container", ready=.35, seconds=.10),
            capture(3, .72),
            capture(4, 1.10),
        ])
        self.assertEqual([r["source_frame"] for r in result["archive"]], [0, 2])
        self.assertEqual(result["counts"]["discard_reasons"], {"replaced": 1})
        second = result["archive"][1]
        self.assertEqual((second["source_time_s"], second["submitted_s"], second["started_s"]), (.2, .35, .6))
        self.assertAlmostEqual(second["finished_s"], .70)
        self.assertAlmostEqual(second["arrival_age_s"], .50)
        self.assertEqual(result["frames"][3]["guarded"]["label"], "container")
        self.assertIsNone(result["frames"][3]["source_only"])
        self.assertEqual(result["frames"][4]["naive"]["label"], "container")
        self.assertEqual(result["frames"][4]["guard_reason"], "source_expired")
        self.assertEqual(result["frames"][4]["boxes"], [BOX])

    def test_cut_invalidates_pending_and_cannot_transfer_running_reply(self):
        result = replay_async([
            capture(0, .00, label="held", seconds=.65),
            capture(1, .15, label="board", seconds=.10),
            capture(2, .30, shot="b", boxes=[MOVED]),
            capture(3, .70, shot="b", boxes=[MOVED]),
        ])
        self.assertEqual(result["counts"]["discard_reasons"], {"cut_reset": 1})
        self.assertEqual(result["counts"]["completed"], 1)
        self.assertFalse(result["archive"][0]["arrival_same_shot"])
        current = result["frames"][-1]
        self.assertEqual(current["naive"]["label"], "held")
        self.assertEqual(current["guard_reason"], "crossed_cut")
        self.assertIsNone(current["guarded"])
        self.assertEqual(current["boxes"], [MOVED])

    def test_exact_window_boundary_archives_active_only(self):
        result = replay_async([
            capture(0, 0., label="held", seconds=.50),
            capture(1, .25, label="board", seconds=.05),
            capture(2, .50),
        ])
        self.assertEqual(result["counts"]["completed_in_window"], 1)
        self.assertEqual(result["counts"]["discard_reasons"], {"window_ended": 1})
        self.assertEqual(result["frames"][-1]["guarded"]["label"], "held")

    def test_arrival_when_source_still_current_without_lookahead(self):
        result = replay_async([capture(0, 0., label="held", seconds=.06), capture(1, .20)])
        self.assertEqual(result["counts"]["same_source_frame_at_arrival"], 1)
        self.assertIsNone(result["frames"][0]["naive"])
        self.assertIsNone(result["frames"][1]["source_only"])
        self.assertEqual(result["frames"][1]["guarded"]["label"], "held")

    def test_ready_delay_can_invalidate_unsubmitted_old_shot(self):
        result = replay_async([
            capture(0, 0., label="held", seconds=.06, ready=.40),
            capture(1, .20, shot="b"),
            capture(2, .42, shot="b"),
        ])
        self.assertEqual(result["counts"]["discard_reasons"], {"stale_submission": 1})
        self.assertEqual(result["archive"], [])

    def test_ambiguous_overlap_rejected_even_when_fresh(self):
        result = replay_async([
            capture(0, 0., label="held", seconds=.06),
            capture(1, .20, boxes=[BOX, [5, 5, 51, 50]]),
        ])
        self.assertEqual(result["frames"][1]["guard_reason"], "ambiguous_current_agreement")
        self.assertIsNone(result["frames"][1]["guarded"])

    def test_cut_and_completion_coincident_starts_new_shot_not_old_pending(self):
        result = replay_async([
            capture(0, 0., label="held", seconds=.5),
            capture(1, .25, label="board", seconds=.1),
            capture(2, .50, shot="b", label="container", seconds=.1),
            capture(3, .70, shot="b"),
        ])
        self.assertEqual(result["counts"]["discard_reasons"], {"cut_reset": 1})
        self.assertEqual([r["started_s"] for r in result["archive"]], [0., .50])
        self.assertEqual(result["frames"][-1]["guarded"]["label"], "container")

    def test_archive_marks_active_completion_after_window(self):
        result = replay_async([
            capture(0, 0., label="held", seconds=.60),
            capture(1, .10, label="board", seconds=.10),
        ])
        self.assertFalse(result["archive"][0]["arrived_in_window"])
        self.assertFalse(result["archive"][0]["arrival_same_shot"])
        self.assertEqual(result["counts"]["discard_reasons"], {"window_ended": 1})


if __name__ == "__main__":
    unittest.main()
