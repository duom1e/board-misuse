import unittest
from copy import deepcopy

from misuse_event_engine import Evidence, Policy, Replay


def policy(
    *, shot="s1", board="b1", start=0, end=100, scope="controlled",
    source="fixture", allowed=("vegetable",), prohibited=("meat",)
):
    return Policy(
        "p1", board, shot, frozenset(allowed), start, end, scope, source,
        frozenset(prohibited),
    )


def observation(
    frame, *, delivered=None, contact="direct", origin="manual",
    shot="s1", board="b1", target="t1", food="meat"
):
    return Evidence(
        frame, frame if delivered is None else delivered, shot, board, target,
        food, contact, origin
    )


class EventReplayTest(unittest.TestCase):
    def setUp(self):
        self.replay = Replay(30)
        self.replay.start_shot("s1", 0)

    def test_historical_extrapolation_stops_at_held_and_container(self):
        for frame in (1, 4, 7):
            self.assertEqual(self.replay.observe(observation(frame), policy()), "controlled_conflict")
        for frame, contact in ((8, "held"), (9, "container")):
            self.assertEqual(
                self.replay.observe(observation(frame, contact=contact), policy()),
                "no_direct_contact",
            )
        episode, = self.replay.finish(9)
        self.assertEqual(episode.frames, [1, 4, 7])
        self.assertEqual((episode.closed_at, episode.close_reason), (8, "held"))

    def test_missing_wrong_expired_and_unproven_policy(self):
        scenarios = (
            None, policy(board="b2"), policy(shot="other"), policy(start=11),
            policy(end=9), policy(scope="unknown"), policy(source=" "),
        )
        for index, rule in enumerate(scenarios):
            with self.subTest(rule=rule):
                self.assertEqual(self.replay.observe(observation(10, target=str(index)), rule), "needs_review")
        self.assertEqual(self.replay.finish(10), [])

    def test_scope_and_food_matching(self):
        self.assertEqual(self.replay.observe(observation(1), policy()), "controlled_conflict")
        self.assertEqual(
            self.replay.observe(observation(2), policy(scope="verified_site")),
            "site_misuse",
        )
        self.assertEqual(self.replay.observe(observation(3, food="vegetable"), policy()), "allowed_contact")
        self.assertEqual([episode.kind for episode in self.replay.finish(3)], ["controlled_conflict", "site_misuse"])

    def test_projection_does_not_certify_contact(self):
        self.assertEqual(
            self.replay.observe(observation(1, origin="projection"), policy(scope="verified_site")),
            "ignored",
        )
        self.assertEqual(self.replay.log[-1]["reason"], "contact_not_certified")
        self.assertEqual(self.replay.finish(1), [])

    def test_duplicate_and_older_result_cannot_consume_confirmation(self):
        replay = Replay(30, confirmations=2)
        replay.start_shot("s1", 0)
        self.assertEqual(replay.observe(observation(1, delivered=3), policy()), "pending")
        self.assertEqual(replay.observe(observation(1, delivered=4), policy()), "ignored")
        self.assertEqual(replay.observe(observation(0, delivered=5, contact="held"), policy()), "ignored")
        self.assertEqual(replay.observe(observation(6), policy()), "controlled_conflict")
        episode, = replay.finish(6)
        self.assertEqual(episode.frames, [1, 6])
        self.assertEqual(episode.confirmed_at, 6)

    def test_stale_result_does_not_close_current_event(self):
        self.replay.observe(observation(10), policy())
        self.assertEqual(
            self.replay.observe(observation(4, delivered=15, contact="held"), policy()),
            "ignored",
        )
        self.assertEqual(self.replay.log[-1]["reason"], "stale")
        self.assertEqual(self.replay.observe(observation(16), policy()), "controlled_conflict")
        episode, = self.replay.finish(16)
        self.assertEqual(episode.frames, [10, 16])

    def test_cut_blocks_old_answers_and_rules(self):
        self.replay.observe(observation(10), policy())
        self.replay.start_shot("s2", 11)
        self.assertEqual(self.replay.observe(observation(10, delivered=12), policy()), "ignored")
        self.assertEqual(self.replay.observe(observation(11, delivered=12, shot="s2"), policy()), "needs_review")
        self.assertEqual(
            self.replay.observe(observation(12, shot="s2"), policy(shot="s2", start=11)),
            "controlled_conflict",
        )
        episodes = self.replay.finish(12)
        self.assertEqual([episode.frames for episode in episodes], [[10], [12]])
        self.assertEqual(episodes[0].close_reason, "shot_cut")

    def test_board_replacement_requires_a_new_binding(self):
        self.replay.observe(observation(10), policy())
        self.replay.replace_board("b1", 11)
        self.assertEqual(self.replay.observe(observation(10, delivered=12), policy()), "ignored")
        self.assertEqual(self.replay.observe(observation(11, delivered=12), policy()), "needs_review")
        self.assertEqual(self.replay.observe(observation(12), policy(start=11)), "controlled_conflict")
        episodes = self.replay.finish(12)
        self.assertEqual(episodes[0].close_reason, "board_replaced")

    def test_retired_target_cannot_resume_without_a_new_identity(self):
        self.replay.observe(observation(10), policy())
        self.replay.observe(observation(11, contact="identity_lost"), policy())
        self.assertEqual(self.replay.observe(observation(12), policy()), "ignored")
        self.assertEqual(self.replay.log[-1]["reason"], "retired_target")
        self.assertEqual(
            self.replay.observe(observation(13, target="new-group"), policy()),
            "controlled_conflict",
        )
        self.assertEqual([episode.frames for episode in self.replay.finish(13)], [[10], [13]])

    def test_gap_and_loss_close_at_last_accepted_contact(self):
        self.replay.observe(observation(1), policy())
        self.replay.advance(11)
        self.replay.observe(observation(12), policy())
        self.assertEqual(self.replay.observe(observation(13, contact="out_of_view"), policy()), "track_lost")
        episodes = self.replay.finish(13)
        self.assertEqual([episode.frames for episode in episodes], [[1], [12]])
        self.assertEqual([episode.close_reason for episode in episodes], ["evidence_gap", "out_of_view"])

    def test_identity_loss_and_cut_have_independent_boundaries(self):
        self.replay.observe(observation(10), policy())
        self.assertEqual(
            self.replay.observe(observation(11, contact="identity_lost"), policy()),
            "track_lost",
        )
        self.replay.start_shot("s2", 20)
        self.replay.observe(observation(20, shot="s2", contact="out_of_view"))
        episode, = self.replay.finish(20)
        self.assertEqual(episode.close_reason, "identity_lost")
        self.assertEqual([row["reason"] for row in self.replay.log[-2:]], ["identity_lost", "out_of_view"])

    def test_rule_expiry_closes_even_within_gap(self):
        self.replay.observe(observation(10), policy(end=10))
        self.replay.advance(11)
        episode, = self.replay.finish(11)
        self.assertEqual(episode.frames, [10])
        self.assertEqual(episode.close_reason, "policy_expired")

    def test_observation_requires_bound_target_and_food(self):
        for frame, kwargs in enumerate(({"board": ""}, {"target": ""}, {"food": ""}), 1):
            self.assertEqual(self.replay.observe(observation(frame, **kwargs), policy()), "needs_review")
        self.assertEqual(self.replay.finish(3), [])

    def test_future_capture_does_not_block_timely_observation(self):
        self.assertEqual(self.replay.observe(observation(3, delivered=2), policy()), "ignored")
        self.assertEqual(self.replay.log[-1]["reason"], "future_capture")
        self.assertEqual(self.replay.observe(observation(2), policy()), "controlled_conflict")

    def test_delivery_clock_accepts_simultaneous_but_not_decreasing(self):
        self.replay.observe(observation(3), policy())
        self.replay.observe(observation(3, target="t2"), policy())
        with self.assertRaisesRegex(ValueError, "monotone"):
            self.replay.observe(observation(2), policy())


class StableEngineTest(unittest.TestCase):
    INVALID_FRAMES = (True, False, -1, 1.5, float("nan"), float("inf"), "1", None)

    def setUp(self):
        self.replay = Replay(30)
        self.replay.start_shot("s1", 0)

    def test_prohibited_defaults_to_empty_without_implicit_conflict(self):
        rule = Policy("p1", "b1", "s1", frozenset({"vegetable"}), 0, 100, "verified_site", "fixture")
        self.assertEqual(rule.prohibited, frozenset())
        self.assertEqual(self.replay.observe(observation(1), rule), "needs_review")
        self.assertEqual(self.replay.log[-1]["reason"], "food_not_covered_by_policy")
        self.assertEqual(self.replay.finish(1), [])

    def test_prohibited_only_policy_is_applicable_in_each_scope(self):
        for index, scope in enumerate(("controlled", "verified_site"), 1):
            with self.subTest(scope=scope):
                rule = policy(allowed=(), scope=scope)
                self.assertTrue(rule.applies("b1", "s1", index))
                expected = "controlled_conflict" if scope == "controlled" else "site_misuse"
                self.assertEqual(self.replay.observe(observation(index), rule), expected)

    def test_unknown_food_needs_review_in_each_scope(self):
        for index, scope in enumerate(("controlled", "verified_site"), 1):
            with self.subTest(scope=scope):
                self.assertEqual(
                    self.replay.observe(observation(index, food="unknown"), policy(scope=scope)),
                    "needs_review",
                )
                self.assertEqual(self.replay.log[-1]["reason"], "food_not_covered_by_policy")
        self.assertEqual(self.replay.finish(2), [])

    def test_empty_policy_is_not_applicable(self):
        rule = policy(allowed=(), prohibited=())
        self.assertFalse(rule.applies("b1", "s1", 1))
        self.assertEqual(self.replay.observe(observation(1), rule), "needs_review")
        self.assertEqual(self.replay.log[-1]["reason"], "missing_or_invalid_policy")

    def test_uncovered_food_closes_event_without_new_conflict(self):
        self.replay.observe(observation(1), policy())
        self.assertEqual(self.replay.observe(observation(2, food="fruit"), policy()), "needs_review")
        episode, = self.replay.finish(2)
        self.assertEqual(episode.frames, [1])
        self.assertEqual(episode.close_reason, "food_not_covered_by_policy")

    def test_uncertified_contacts_only_append_diagnostics(self):
        self.replay.observe(observation(10), policy())
        before = deepcopy({key: value for key, value in vars(self.replay).items() if key != "log"})
        for origin in ("qwen", "yolo", "projection", ""):
            for contact in ("direct", "held", "container", "unknown", "identity_lost", "out_of_view"):
                with self.subTest(origin=origin, contact=contact):
                    self.assertEqual(
                        self.replay.observe(observation(20, delivered=100, origin=origin, contact=contact), policy()),
                        "ignored",
                    )
                    after = {key: value for key, value in vars(self.replay).items() if key != "log"}
                    self.assertEqual(after, before)
                    self.assertEqual(self.replay.log[-1]["reason"], "contact_not_certified")
        self.assertEqual(self.replay.observe(observation(11), policy()), "controlled_conflict")
        episode, = self.replay.finish(11)
        self.assertEqual(episode.frames, [10, 11])

    def test_uncertified_older_delivery_does_not_fail_or_rewind_clock(self):
        self.replay.observe(observation(10), policy())
        self.assertEqual(self.replay.observe(observation(1, origin="qwen"), policy()), "ignored")
        self.assertEqual(self.replay.now, 10)
        self.assertEqual(self.replay.active["b1", "t1"].frames, [10])

    def test_uncertified_capture_does_not_consume_confirmation_or_seen(self):
        replay = Replay(30, confirmations=2)
        replay.start_shot("s1", 0)
        self.assertEqual(replay.observe(observation(10), policy()), "pending")
        self.assertEqual(replay.observe(observation(11, origin="qwen"), policy()), "ignored")
        self.assertEqual(replay.observe(observation(11), policy()), "controlled_conflict")
        episode, = replay.finish(11)
        self.assertEqual(episode.frames, [10, 11])
        self.assertEqual(episode.confirmed_at, 11)

    def test_validated_review_can_certify_contact(self):
        self.assertEqual(
            self.replay.observe(observation(1, origin="validated_review"), policy()),
            "controlled_conflict",
        )

    def test_evidence_rejects_invalid_capture_and_delivery_frames(self):
        for value in self.INVALID_FRAMES:
            for field in ("frame", "delivered"):
                with self.subTest(value=value, field=field):
                    args = dict(frame=1, delivered=1, shot="s1", board="b1", target="t1",
                                food="meat", contact="direct", origin="manual")
                    args[field] = value
                    with self.assertRaisesRegex(ValueError, "non-negative integer"):
                        Evidence(**args)

    def test_policy_rejects_invalid_frame_bounds(self):
        for value in self.INVALID_FRAMES:
            for field in ("start", "end"):
                with self.subTest(value=value, field=field):
                    with self.assertRaisesRegex(ValueError, "non-negative integer"):
                        policy(**{field: value})
        with self.assertRaisesRegex(ValueError, "starts must not exceed ends"):
            policy(start=2, end=1)

    def test_policy_applies_rejects_invalid_frame(self):
        rule = policy()
        for value in self.INVALID_FRAMES:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    rule.applies("b1", "s1", value)

    def test_invalid_lifecycle_frames_leave_state_unchanged(self):
        self.replay.observe(observation(1), policy())
        before = deepcopy(vars(self.replay))
        for operation in ("advance", "start_shot", "replace_board", "finish"):
            for value in self.INVALID_FRAMES:
                with self.subTest(operation=operation, value=value):
                    args = ("s2", value) if operation == "start_shot" else (
                        ("b1", value) if operation == "replace_board" else (value,)
                    )
                    with self.assertRaisesRegex(ValueError, "non-negative integer"):
                        getattr(self.replay, operation)(*args)
                    self.assertEqual(vars(self.replay), before)

    def test_invalid_fps_is_rejected(self):
        for value in (True, False, 0, -1, float("nan"), float("inf"), "30", None, 10**1000):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "fps"):
                    Replay(value)

    def test_invalid_confirmation_count_is_rejected(self):
        for value in (True, False, 0, -1, 1.5, float("nan"), float("inf"), "2", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "thresholds"):
                    Replay(30, confirmations=value)

    def test_invalid_time_thresholds_are_rejected(self):
        for field in ("max_age_seconds", "max_gap_seconds"):
            for value in (True, False, -1, float("nan"), float("inf"), "0.3", None, 10**1000):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "thresholds"):
                        Replay(30, **{field: value})

    def test_zero_frame_and_zero_thresholds_are_valid(self):
        replay = Replay(30.0, max_age_seconds=0, max_gap_seconds=0, confirmations=1)
        replay.start_shot("s1", 0)
        self.assertEqual(replay.observe(observation(0), policy()), "controlled_conflict")
        episode, = replay.finish(0)
        self.assertEqual(episode.frames, [0])

    def test_shot_id_cannot_be_reused_and_rejection_is_atomic(self):
        self.replay.observe(observation(1), policy())
        before = deepcopy(vars(self.replay))
        with self.assertRaisesRegex(ValueError, "already been used"):
            self.replay.start_shot("s1", 2)
        self.assertEqual(vars(self.replay), before)
        self.replay.start_shot("s2", 2)
        before = deepcopy(vars(self.replay))
        with self.assertRaisesRegex(ValueError, "already been used"):
            self.replay.start_shot("s1", 3)
        self.assertEqual(vars(self.replay), before)

    def test_shot_id_must_be_a_nonempty_string(self):
        before = deepcopy(vars(self.replay))
        for shot in ("", " ", None, 1, True):
            with self.subTest(shot=shot):
                with self.assertRaisesRegex(ValueError, "non-empty string"):
                    self.replay.start_shot(shot, 1)
                self.assertEqual(vars(self.replay), before)

    def test_finish_seals_all_public_mutations_including_diagnostics(self):
        self.replay.observe(observation(1), policy())
        episode, = self.replay.finish(1)
        self.assertEqual(episode.close_reason, "end_of_replay")
        before = deepcopy(vars(self.replay))
        operations = (
            lambda: self.replay.advance(2),
            lambda: self.replay.start_shot("s2", 2),
            lambda: self.replay.replace_board("b1", 2),
            lambda: self.replay.observe(observation(2), policy()),
            lambda: self.replay.observe(observation(2, origin="qwen"), policy()),
            lambda: self.replay.finish(2),
        )
        for index, operation in enumerate(operations):
            with self.subTest(operation=index):
                with self.assertRaisesRegex(RuntimeError, "finished"):
                    operation()
                self.assertEqual(vars(self.replay), before)

    def test_finish_does_not_promote_pending_episode(self):
        replay = Replay(30, confirmations=2)
        replay.start_shot("s1", 0)
        self.assertEqual(replay.observe(observation(1), policy()), "pending")
        self.assertEqual(replay.finish(1), [])
        self.assertIsNone(replay.episodes[0].confirmed_at)

    def test_replacing_board_clears_only_its_seen_and_retired_targets(self):
        for board in ("b1", "b2"):
            self.replay.observe(observation(1, board=board), policy(board=board))
        for board in ("b1", "b2"):
            self.replay.observe(observation(2, board=board, contact="identity_lost"), policy(board=board))
        self.replay.replace_board("b1", 2)
        self.assertNotIn(("b1", "t1"), self.replay.seen)
        self.assertNotIn(("b1", "t1"), self.replay.retired_targets)
        self.assertEqual(self.replay.seen["b2", "t1"], 2)
        self.assertIn(("b2", "t1"), self.replay.retired_targets)
        self.assertEqual(self.replay.observe(observation(2), policy(start=2)), "controlled_conflict")
        self.assertEqual(self.replay.observe(observation(3, board="b2"), policy(board="b2")), "ignored")
        self.assertEqual(self.replay.log[-1]["reason"], "retired_target")

    def test_decreasing_clock_does_not_mutate_state(self):
        self.replay.observe(observation(10), policy())
        before = deepcopy(vars(self.replay))
        with self.assertRaisesRegex(ValueError, "monotone"):
            self.replay.observe(observation(9), policy())
        self.assertEqual(vars(self.replay), before)


if __name__ == "__main__":
    unittest.main()
