"""Task-local context ledger, deduplicated image store, and transactional wire commits."""

from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
import hashlib

from bridge.protocol import compact_state


def _angle_delta_deg(first, second):
    diff = abs(first - second) % 360.0
    return min(diff, 360.0 - diff)


def _update_arm_entry(arm_entry: dict, *, tcp=None, opening_m=None, contact=None, has_contact=False, drive=None, clear_drive=False):
    if isinstance(tcp, dict):
        arm_entry["tcp"] = deepcopy(tcp)
    if opening_m is not None:
        arm_entry["opening_m"] = opening_m
    if has_contact:
        arm_entry["contact"] = deepcopy(contact)
    if drive is not None:
        arm_entry["drive_target_opening_m"] = drive
    elif clear_drive:
        arm_entry.pop("drive_target_opening_m", None)


def merge_turn_state(previous, turn_result):
    """Advance the model-visible state baseline using motion/state receipts from a turn."""
    if not isinstance(turn_result, dict):
        return previous
    state = deepcopy(previous) if isinstance(previous, dict) else None

    def _target_arm_dict(arm_name: str | None) -> dict | None:
        nonlocal state
        if state is None:
            return None
        arms = state.get("arms")
        if isinstance(arms, dict):
            if arm_name and arm_name in arms and isinstance(arms[arm_name], dict):
                return arms[arm_name]
            if len(arms) == 1:
                only = next(iter(arms.values()))
                return only if isinstance(only, dict) else None
            return None
        return state if "tcp" in state else None

    for item in turn_result.get("feedback") or ():
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if name in ("get_info", "wait") and isinstance(item.get("state"), dict):
            state = compact_state(item["state"])
            continue
        if name == "move":
            entry = _target_arm_dict(item.get("arm"))
            if entry is not None:
                has_contact = "contact" in item
                contact = item.get("contact")
                _update_arm_entry(
                    entry,
                    tcp=item.get("actual"),
                    contact=contact,
                    has_contact=has_contact,
                    clear_drive=has_contact and contact == "no_contact",
                )
        elif name == "grip":
            entry = _target_arm_dict(item.get("arm"))
            if entry is not None:
                drive = item.get("drive_target_opening_m")
                _update_arm_entry(
                    entry,
                    opening_m=item.get("measured_opening_m"),
                    contact=item.get("contact"),
                    has_contact="contact" in item,
                    drive=drive,
                    clear_drive=drive is None and item.get("measured_opening_m") is not None,
                )

    moved_arms = turn_result.get("moved_arms")
    if isinstance(moved_arms, dict):
        for arm_name, info in moved_arms.items():
            if not isinstance(info, dict):
                continue
            entry = _target_arm_dict(arm_name)
            if entry is None:
                continue
            drive = info.get("drive_target_opening_m")
            has_contact = "contact" in info
            contact = info.get("contact")
            _update_arm_entry(
                entry,
                tcp=info.get("tcp"),
                opening_m=info.get("opening_m"),
                contact=contact,
                has_contact=has_contact,
                drive=drive,
                clear_drive=(drive is None and (info.get("opening_m") is not None or (has_contact and contact == "no_contact"))),
            )
    return state


def state_changed(previous, current):
    if previous is None:
        return True
    if type(previous) is not type(current):
        return True
    if isinstance(current, dict):
        if "arms" in current and "arms" in previous:
            return (previous["arms"].keys() != current["arms"].keys()
                    or any(state_changed(previous["arms"][k], current["arms"][k]) for k in current["arms"]))
        if "tcp" in current and "tcp" in previous:
            for key in ("contact", "drive_target_opening_m"):
                if previous.get(key) != current.get(key):
                    return True
            if abs(previous.get("opening_m", 0) - current.get("opening_m", 0)) > 0.0005:
                return True
            if any(abs(a - b) > 0.0005 for a, b in zip(previous["tcp"]["position_m"], current["tcp"]["position_m"])):
                return True
            if any(_angle_delta_deg(a, b) > 0.1
                   for a, b in zip(previous["tcp"]["euler_deg"], current["tcp"]["euler_deg"])):
                return True
            return False
    return previous != current


class ImageStore:
    """Deduplicate JPEG frames by content digest and lazily cache Base64 payloads and data URLs."""

    def __init__(self):
        self._blobs = {}
        self._b64 = {}
        self._urls = {}

    def put(self, jpeg: bytes) -> str:
        image_id = hashlib.sha1(jpeg).hexdigest()[:16]
        self._blobs.setdefault(image_id, jpeg)
        return image_id

    def base64_data(self, image_id: str) -> str:
        encoded = self._b64.get(image_id)
        if encoded is None:
            encoded = base64.b64encode(self._blobs[image_id]).decode("ascii")
            self._b64[image_id] = encoded
        return encoded

    def data_url(self, image_id: str) -> str:
        url = self._urls.get(image_id)
        if url is None:
            url = "data:image/jpeg;base64," + self.base64_data(image_id)
            self._urls[image_id] = url
        return url

    def encode_base64(self, jpeg: bytes) -> str:
        return self.base64_data(self.put(jpeg))

    def encode(self, jpeg: bytes) -> str:
        return self.data_url(self.put(jpeg))

    def __len__(self) -> int:
        return len(self._blobs)


@dataclass(frozen=True)
class LedgerTurn:
    batch_id: int
    tools: list[dict]
    result: dict | None
    image_ids: tuple[str, ...]


@dataclass
class PendingCommit:
    messages: list[dict]
    sent_state: object
    sent_skills: dict[str, str] | None
    sent_guidance: int
    turns: tuple
    error_count: int
    consumed_images: bool


class ContextStore:
    """Own the append-only wire transcript, structured turn ledger, and delta sync cursors."""

    def __init__(self):
        self.images = ImageStore()
        self.messages: list[dict] = []
        self.ledger: list[LedgerTurn] = []
        self.sent_state = None
        self.sent_skills: dict[str, str] | None = None
        self.sent_guidance = 0

    @classmethod
    def snapshot(cls, context: dict) -> ContextStore:
        """Read-only view of context's store state without mutating context."""
        store = context.get("context_store")
        if isinstance(store, cls):
            return store
        store = cls()
        if previous := context.get("model_messages"):
            store.messages = list(previous)
        if "sent_state" in context:
            store.sent_state = deepcopy(context["sent_state"])
        if "sent_skills" in context:
            store.sent_skills = dict(context["sent_skills"])
        if "sent_guidance" in context:
            store.sent_guidance = context["sent_guidance"]
        return store

    @classmethod
    def for_context(cls, context: dict) -> ContextStore:
        store = context.get("context_store")
        if isinstance(store, cls):
            return store
        store = cls.snapshot(context)
        context["context_store"] = store
        return store

    @property
    def has_history(self) -> bool:
        return bool(self.messages)

    def skills_delta(self, skills: dict[str, str]) -> dict | None:
        if self.sent_skills is None:
            return None
        upsert = {name: text for name, text in skills.items() if self.sent_skills.get(name) != text}
        delete = [name for name in self.sent_skills if name not in skills]
        if not upsert and not delete:
            return None
        patch = {}
        if upsert:
            patch["upsert"] = upsert
        if delete:
            patch["delete"] = delete
        return patch

    def commit(self, context: dict, pending: PendingCommit, assistant_items: list[dict]):
        """Atomically commit a succeeded round and drain consumed queues from context."""
        self.messages = [*pending.messages, *assistant_items]
        if pending.sent_state is not None:
            self.sent_state = deepcopy(pending.sent_state)
            context.pop("state", None)
            context.pop("force_state", None)
        if pending.sent_skills is not None:
            self.sent_skills = dict(pending.sent_skills)
        self.sent_guidance = max(self.sent_guidance, pending.sent_guidance)

        for turn in pending.turns:
            image_ids = tuple(self.images.put(jpeg) for jpeg in turn.images)
            self.ledger.append(LedgerTurn(turn.batch.batch_id, turn.batch.tools, turn.result, image_ids))
            if self.sent_state is not None:
                self.sent_state = merge_turn_state(self.sent_state, turn.result)

        if pending.turns:
            del context["turns"][:len(pending.turns)]
        if pending.error_count and "errors" in context:
            del context["errors"][:pending.error_count]
        if pending.consumed_images:
            context.pop("images", None)
        context["model_messages"] = self.messages
        context["sent_guidance"] = self.sent_guidance
        if self.sent_state is not None:
            context["sent_state"] = self.sent_state
        if self.sent_skills is not None:
            context["sent_skills"] = self.sent_skills
