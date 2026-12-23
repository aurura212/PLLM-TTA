"""Versioned, immutable teacher support for Pref-SDPO and aligned SFT."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def rubric_hash(text):
    text = str(text or "").strip()
    return hashlib.sha256(text.encode()).hexdigest()[:12] if text else ""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_digest():
    return fingerprint({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in Path(__file__).parent.glob("*.py")})


def append_record(path, record):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def truncate_records(path, last):
    if path.exists():
        tmp = path.with_suffix(".tmp")
        with path.open() as src, tmp.open("w") as dst:
            for line in src:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        break
                    raise
                if row["round"] <= last:
                    dst.write(line)
        tmp.replace(path)


class ReplaySupport:
    """The cache lives inside a run. Its scope binds model, template and generation settings."""

    def __init__(self, folder, scope, mode, generate, source=None):
        self.folder = folder
        self.scope = scope
        self.mode = mode
        self.generate = generate
        self.source = source
        self.cache = {}
        self.schedule = {}
        self.pending = None
        if source:
            with (source / "replay_audit.jsonl").open() as f:
                for line in f:
                    r = json.loads(line)
                    key = (r["round"], r["attempt"], r["slot"])
                    if key in self.schedule:
                        raise ValueError("Duplicate source supervision")
                    self.schedule[key] = r
            with (source / "teacher_support.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    self.cache[row["key"]] = row
        elif (folder / "teacher_support.jsonl").exists():
            with (folder / "teacher_support.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    self.cache[row["key"]] = row

    def resolve(self, item, current, attempt, slot, optimizer_step):
        if "semantic_digest" in current or "semantic_digest" in item:
            from pref_sdpo.semantics import verify
            verify(item)
            verify(current)
        historical = item["active_rubric"]
        original = rubric_hash(historical)
        texts = item["teacher_rollouts"]
        if item["active_rubric_hash"] != original or item["teacher_rubric_hash"] != original:
            raise ValueError("Source teacher version mismatch")
        if historical and (not texts or not texts[0].strip()):
            raise ValueError("Missing source teacher text")
        target = current if self.mode == "refresh_current" else item
        rubric = target["active_rubric"]
        version = rubric_hash(rubric)
        key = fingerprint([self.scope, item["query"], rubric])
        changed = rubric != historical
        hit = key in self.cache
        tokens = 0
        if self.source:
            ref = self.schedule[(current["round"], attempt, slot)]
            if ref["key"] != key or ref["source_round"] != item["round"]:
                raise ValueError("SFT replay order differs from teacher")
            texts = self.cache[key]["texts"]
            if fingerprint(texts) != ref["teacher_rollout_hash"]:
                raise ValueError("Corrupt teacher support")
        elif changed:
            if hit:
                texts = self.cache[key]["texts"]
            elif rubric:
                texts, tokens = self.generate(item["query"], rubric)
            else:
                texts = []
        if rubric and (not texts or not texts[0].strip()):
            raise ValueError("Empty refreshed teacher response")
        if not hit:
            stored = dict(round=current["round"], key=key, texts=texts)
            self.cache[key] = stored
            append_record(self.folder / "teacher_support.jsonl", stored)
        elif texts != self.cache[key]["texts"]:
            raise ValueError("Non-deterministic teacher support")
        record = dict(round=current["round"], attempt=attempt, slot=slot, optimizer_step=optimizer_step,
                      source_round=item["round"], source_rubric_hash=original,
                      supervision_rubric_hash=version, teacher_rubric_hash=version,
                      teacher_rollout_hash=fingerprint(texts), key=key,
                      refresh_performed=bool(changed and not hit and rubric),
                      refresh_cache_hit=changed and hit, teacher_generation_tokens=tokens)
        if self.pending is not None:
            self.pending.append(record)
        else:
            append_record(self.folder / "replay_audit.jsonl", record)
        return dict(item, teacher_rollouts=texts, teacher_rubric_hash=version,
                    active_rubric=rubric, active_rubric_hash=version), rubric, target["confidence_weight"]
