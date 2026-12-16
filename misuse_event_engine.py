"""Causal replay of certified contact evidence and explicit board-use rules.

Source/hash joins, target-to-food bindings, and policy selection belong to the
caller. Model evidence is diagnostic only and cannot advance replay state.
"""
from dataclasses import dataclass, field
from math import isfinite


def _validate_frame(frame, name="frame"):
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class Policy:
    id: str
    board: str
    shot: str
    allowed: frozenset[str]
    starts: int
    ends: int
    scope: str
    provenance: str
    prohibited: frozenset[str] = frozenset()

    def __post_init__(self):
        _validate_frame(self.starts, "policy starts")
        _validate_frame(self.ends, "policy ends")
        if self.starts > self.ends:
            raise ValueError("policy starts must not exceed ends")

    def applies(self, board, shot, frame):
        _validate_frame(frame)
        return (
            bool(self.id and self.provenance.strip())
            and self.board == board
            and self.shot == shot
            and self.starts <= frame <= self.ends
            and self.scope in {"controlled", "verified_site"}
            and bool(self.allowed or self.prohibited)
        )


@dataclass(frozen=True)
class Evidence:
    frame: int
    delivered: int
    shot: str
    board: str
    target: str
    food: str
    contact: str
    origin: str

    def __post_init__(self):
        _validate_frame(self.frame, "capture frame")
        _validate_frame(self.delivered, "delivery frame")


@dataclass
class Episode:
    shot: str
    board: str
    target: str
    food: str
    policy_id: str
    kind: str
    policy_ends: int
    frames: list[int] = field(default_factory=list)
    confirmed_at: int | None = None
    closed_at: int | None = None
    close_reason: str | None = None


class Replay:
    def __init__(
        self, fps, *, max_age_seconds=0.30, max_gap_seconds=0.30, confirmations=1
    ):
        if not _finite_number(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        if (
            isinstance(confirmations, bool)
            or not isinstance(confirmations, int)
            or confirmations < 1
            or any(
                not _finite_number(value) or value < 0
                for value in (max_age_seconds, max_gap_seconds)
            )
        ):
            raise ValueError("invalid replay thresholds")
        self.fps = fps
        self.max_age = max_age_seconds
        self.max_gap = max_gap_seconds
        self.confirmations = confirmations
        self.now = -1
        self.shot = None
        self.shot_start = -1
        self.active = {}
        self.board_since = {}
        self.seen = {}
        self.retired_targets = set()
        self.episodes = []
        self.log = []
        self._started_shots = set()
        self._finished = False

    def _ensure_open(self):
        if self._finished:
            raise RuntimeError("replay is finished")

    def _close(self, key, reason):
        episode = self.active.pop(key, None)
        if episode is not None:
            episode.closed_at = self.now
            episode.close_reason = reason

    def _set_clock(self, frame):
        self._ensure_open()
        _validate_frame(frame)
        if frame < self.now:
            raise ValueError("delivery clock must be monotone")
        self.now = frame

    def _expire(self):
        for key, episode in list(self.active.items()):
            if self.now > episode.policy_ends:
                self._close(key, "policy_expired")
            elif self._over_gap(self.now, episode.frames[-1]):
                self._close(key, "evidence_gap")

    def advance(self, frame):
        self._set_clock(frame)
        self._expire()

    def _over_gap(self, newer, older):
        return (newer - older) / self.fps > self.max_gap

    def start_shot(self, shot, frame):
        self._ensure_open()
        if not isinstance(shot, str) or not shot.strip():
            raise ValueError("shot ID must be a non-empty string")
        if shot in self._started_shots:
            raise ValueError("shot ID has already been used")
        self._set_clock(frame)
        for key in list(self.active):
            self._close(key, "shot_cut")
        self.shot, self.shot_start = shot, frame
        self._started_shots.add(shot)
        self.board_since.clear()
        self.seen.clear()
        self.retired_targets.clear()

    def replace_board(self, board, frame):
        self._set_clock(frame)
        for key in list(self.active):
            if key[0] == board:
                self._close(key, "board_replaced")
        self.board_since[board] = frame
        self.seen = {key: seen for key, seen in self.seen.items() if key[0] != board}
        self.retired_targets = {key for key in self.retired_targets if key[0] != board}
        self._expire()

    def _record(self, evidence, outcome, reason):
        self.log.append(
            {
                "frame": evidence.frame,
                "delivered": evidence.delivered,
                "shot": evidence.shot,
                "board": evidence.board,
                "target": evidence.target,
                "food": evidence.food,
                "contact": evidence.contact,
                "origin": evidence.origin,
                "outcome": outcome,
                "reason": reason,
            }
        )
        return outcome

    def observe(self, evidence, policy=None):
        self._ensure_open()
        if evidence.origin not in {"manual", "validated_review"}:
            return self._record(evidence, "ignored", "contact_not_certified")
        _validate_frame(evidence.frame, "capture frame")
        self.advance(evidence.delivered)
        key = (evidence.board, evidence.target)
        boundary = max(self.shot_start, self.board_since.get(evidence.board, -1))
        if evidence.shot != self.shot or evidence.frame < boundary:
            return self._record(evidence, "ignored", "invalidated_identity")
        if evidence.frame > evidence.delivered:
            return self._record(evidence, "ignored", "future_capture")
        if (evidence.delivered - evidence.frame) / self.fps > self.max_age:
            return self._record(evidence, "ignored", "stale")
        if evidence.frame <= self.seen.get(key, -1):
            return self._record(evidence, "ignored", "duplicate_or_older_capture")

        self.seen[key] = evidence.frame
        if key in self.retired_targets and evidence.contact not in {"identity_lost", "out_of_view"}:
            return self._record(evidence, "ignored", "retired_target")
        kind, reason = self._classify(evidence, policy)
        if kind == "track_lost" and reason == "identity_lost":
            self.retired_targets.add(key)
        if kind not in {"controlled_conflict", "site_misuse"}:
            self._close(key, reason)
            return self._record(evidence, kind, reason)

        episode = self.active.get(key)
        if episode is not None and (
            self._over_gap(evidence.frame, episode.frames[-1])
            or (episode.food, episode.policy_id, episode.kind, episode.policy_ends)
            != (evidence.food, policy.id, kind, policy.ends)
        ):
            self._close(key, "evidence_gap_or_rule_change")
            episode = None
        if episode is None:
            episode = Episode(
                evidence.shot,
                evidence.board,
                evidence.target,
                evidence.food,
                policy.id,
                kind,
                policy.ends,
            )
            self.episodes.append(episode)
            self.active[key] = episode
        episode.frames.append(evidence.frame)
        if episode.confirmed_at is None and len(episode.frames) >= self.confirmations:
            episode.confirmed_at = evidence.delivered
        if episode.confirmed_at is None:
            return self._record(evidence, "pending", "awaiting_confirmation")
        return self._record(evidence, kind, reason)

    def _classify(self, evidence, policy):
        if evidence.contact in {"out_of_view", "identity_lost"}:
            return "track_lost", evidence.contact
        if not (evidence.board and evidence.target):
            return "needs_review", "unbound_identity"
        if evidence.contact in {"held", "container"}:
            return "no_direct_contact", evidence.contact
        if evidence.contact != "direct" or not evidence.food:
            return "needs_review", "unknown_contact_or_food"
        if (
            policy is None
            or not policy.applies(evidence.board, evidence.shot, evidence.frame)
            or policy.starts < self.board_since.get(evidence.board, -1)
            or evidence.delivered > policy.ends
        ):
            return "needs_review", "missing_or_invalid_policy"
        if evidence.food in policy.allowed:
            return "allowed_contact", "matched_rule"
        if evidence.food not in policy.prohibited:
            return "needs_review", "food_not_covered_by_policy"
        if policy.scope == "controlled":
            return "controlled_conflict", "mismatched_controlled_rule"
        return "site_misuse", "mismatched_verified_site_rule"

    def finish(self, frame):
        self._set_clock(frame)
        self._expire()
        for key in list(self.active):
            self._close(key, "end_of_replay")
        self._finished = True
        return [episode for episode in self.episodes if episode.confirmed_at is not None]
