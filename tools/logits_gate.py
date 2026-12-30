#!/usr/bin/env python3
"""Teacher-forced-style greedy logits gate for the qwen3.8-2B contract.

Runs plain greedy decode (the exact bench trajectory, one host sync per
step) on the 10 corpus prompts and records, per step: the argmax token id
and its top-1 logit. Comparing two arms (--compare <other.json>) then
reports: prompts with any token flip, the first flip position, and the
max |delta top-1 logit| over the matched prefix (before the first flip) —
the cascade after a flip is uninformative by construction.

The compare refuses a receipt that does not cover the same prompt set:
a shorter ``records`` list, a different prompt length or token digest, or
a shorter step list would silently truncate the zip or compare unrelated
prompts and report ``flipped_prompts: 0`` on a partial or mismatched run.

Gate (contract + kernel-flags.md): 0 flips AND max prefix delta within
2 bf16 quanta of the top-1 logit scale.
"""
import argparse
import hashlib
import json
import math


def prompt_digest(ids):
    """Stable SHA-256 hex digest of a prompt's token ID sequence."""
    payload = json.dumps(
        [int(t) for t in ids], separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _valid_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _require_prompt_sha256(record, where):
    digest = record.get("prompt_sha256")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError(
            f"{where} is missing prompt_sha256 — cannot verify prompt identity")
    return digest


def _finite_logit(v, where):
    """A NaN/inf logit (or a JSON whole number past the float range, which
    raises OverflowError in math.isfinite) is a broken record, not a 0.0
    delta: max(0.0, nan) keeps the 0.0 and the gate would pass on it."""
    ok = isinstance(v, (int, float)) and not isinstance(v, bool)
    if ok:
        try:
            ok = math.isfinite(v)
        except OverflowError:
            ok = False
    if not ok:
        raise ValueError(f"{where}: logit must be a finite number, got {v!r}")


def compare_receipts(records, other):
    """Zip two recorded runs step-for-step and report flips + prefix delta.

    Refuses (ValueError) any coverage mismatch: a zip that truncates to
    the shorter side would pass a gate on fewer prompts or fewer steps
    than the run actually covered. A run with no prompts or no steps is
    refused too — 0 flips on zero evidence is not a pass.
    """
    if not records or not other:
        raise ValueError(
            "a comparison needs prompt records on both sides; an empty "
            "run would report 0 flips on no evidence")
    if len(records) != len(other):
        raise ValueError(
            f"receipt has {len(other)} prompt records, this run has "
            f"{len(records)} — the runs must cover the same prompt set")
    flips = 0
    first_flips = []
    max_delta = 0.0
    for mine, theirs in zip(records, other):
        m_idx = mine.get("prompt_idx")
        t_idx = theirs.get("prompt_idx")
        if not _valid_int(m_idx) or not _valid_int(t_idx) or m_idx != t_idx:
            raise ValueError(
                f"prompt_idx {m_idx} vs receipt's "
                f"{t_idx} — the runs must cover the "
                "same prompt set")
        m_len = mine.get("prompt_len")
        t_len = theirs.get("prompt_len")
        if not _valid_int(m_len) or not _valid_int(t_len) or m_len != t_len:
            raise ValueError(
                f"prompt {m_idx} prompt_len "
                f"{m_len} vs receipt's "
                f"{t_len} — the runs must cover the "
                "same prompt set")
        m_sha = _require_prompt_sha256(mine, f"prompt {m_idx}")
        t_sha = _require_prompt_sha256(theirs, f"receipt prompt {t_idx}")
        if m_sha != t_sha:
            raise ValueError(
                f"prompt {m_idx} prompt_sha256 "
                f"{m_sha[:12]} vs receipt's {t_sha[:12]} — the runs must "
                "cover the same prompt set")
        if not mine["steps"]:
            raise ValueError(
                f"prompt {mine.get('prompt_idx')} has no steps — a gate "
                "needs at least one step of evidence")
        if len(mine["steps"]) != len(theirs["steps"]):
            raise ValueError(
                f"prompt {mine.get('prompt_idx')} has "
                f"{len(theirs['steps'])} steps in the receipt vs "
                f"{len(mine['steps'])} here — step counts must match")
        ff = None
        for si, (s1, s2) in enumerate(zip(mine["steps"], theirs["steps"])):
            _finite_logit(s1["logit"], f"prompt {mine.get('prompt_idx')} step {si}")
            _finite_logit(s2["logit"], f"prompt {mine.get('prompt_idx')} step {si} of the receipt")
            if s1["tok"] != s2["tok"]:
                ff = si
                break
            max_delta = max(max_delta, abs(s1["logit"] - s2["logit"]))
        if ff is not None:
            flips += 1
            first_flips.append({"prompt_idx": mine["prompt_idx"], "step": ff})
    return {"flipped_prompts": flips,
            "first_flips": first_flips,
            "max_abs_logit_delta_prefix": max_delta}


def _decode_steps(stream, n_steps, prompt_idx):
    """`n_steps` tokens of the decode stream; an early end is a named
    refusal, not a bare StopIteration — generate_step stops only at
    max_tokens today, but a stream that ends early leaves a short
    window, and the gate needs the full one."""
    out = []
    for _ in range(n_steps):
        try:
            tokv, _logprobs = next(stream)
        except StopIteration:
            raise SystemExit(
                f"logits-gate: prompt {prompt_idx} decode stream ended "
                f"after {len(out)} of {n_steps} steps — a gate needs "
                "the full window") from None
        out.append({"tok": int(tokv)})
    return out


def _check_top_matches(top, recorded, prompt_idx, step):
    """The teacher-forced top-1 must reproduce the recorded token. A bare
    assert here was stripped by `python -O`, letting a divergent second
    pass record logits for a trajectory the model never decoded."""
    if int(top) != recorded:
        raise SystemExit(
            f"logits-gate: prompt {prompt_idx} step {step}: teacher-forced "
            f"top-1 {int(top)} != recorded token {recorded} — the second "
            "pass cannot reproduce the decode, so no logit on it is "
            "evidence")


def check_coverage(other, n_prompts, n_steps):
    """Refuse a receipt whose prompt/step counts or prompt identity fields
    cannot match this run — checked before the model loads so a bad
    receipt does not cost a run."""
    if n_prompts < 1 or not other:
        raise ValueError(
            "a comparison needs prompt records on both sides; an empty "
            "run would report 0 flips on no evidence")
    if n_steps < 1:
        raise ValueError("a gate needs at least one step of evidence")
    if len(other) != n_prompts:
        raise ValueError(
            f"receipt has {len(other)} prompt records, this run covers "
            f"{n_prompts} — the runs must cover the same prompt set")
    for o in other:
        _require_prompt_sha256(o, f"receipt prompt {o.get('prompt_idx')}")
        if len(o.get("steps") or ()) != n_steps:
            raise ValueError(
                f"receipt prompt {o.get('prompt_idx')} has "
                f"{len(o.get('steps') or ())} steps vs --steps {n_steps} "
                "— step counts must match")


def check_prompt_identities(other, encoded_prompts):
    """Verify each encoded prompt's index, length, and SHA-256 digest
    against a comparison receipt before running decode."""
    if not encoded_prompts or not other:
        raise ValueError(
            "a comparison needs prompt records on both sides; an empty "
            "run would report 0 flips on no evidence")
    if len(other) != len(encoded_prompts):
        raise ValueError(
            f"receipt has {len(other)} prompt records, this run covers "
            f"{len(encoded_prompts)} — the runs must cover the same prompt set")
    for pi, (ids, o) in enumerate(zip(encoded_prompts, other)):
        t_idx = o.get("prompt_idx")
        if not _valid_int(t_idx) or t_idx != pi:
            raise ValueError(
                f"prompt_idx {pi} vs receipt's {t_idx} — "
                "the runs must cover the same prompt set")
        t_len = o.get("prompt_len")
        if not _valid_int(t_len) or t_len != len(ids):
            raise ValueError(
                f"prompt {pi} prompt_len {len(ids)} vs receipt's "
                f"{t_len} — the runs must cover the same "
                "prompt set")
        m_sha = prompt_digest(ids)
        t_sha = _require_prompt_sha256(o, f"receipt prompt {t_idx}")
        if m_sha != t_sha:
            raise ValueError(
                f"prompt {pi} prompt_sha256 {m_sha[:12]} vs receipt's "
                f"{t_sha[:12]} — the runs must cover the same prompt set")


def write_then_compare(result, other, out_path):
    """Write the run's records first, then compare: a coverage refusal
    must not throw away a finished run. Returns the compare report."""
    with open(out_path, "w") as f:
        json.dump(result, f)
    compare = compare_receipts(result["records"], other)
    result["compare"] = compare
    with open(out_path, "w") as f:
        json.dump(result, f)
    return compare


def main():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.generate import generate_step

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--compare", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.prompts) as f:
        prompts = [json.loads(l)["text"] for l in f if l.strip()][: a.limit]
    if not prompts:
        raise SystemExit(
            "logits-gate: no prompts to run (empty prompts file or --limit 0) "
            "— a gate needs evidence")
    if a.steps < 1:
        raise SystemExit("logits-gate: --steps must be at least 1")

    other = None
    if a.compare:
        with open(a.compare) as f:
            other = json.load(f)["records"]
        try:
            check_coverage(other, len(prompts), a.steps)
        except ValueError as e:
            raise SystemExit(f"logits-gate: {e}")

    model, tok = load(a.model)
    encoded = [tok.encode(text) for text in prompts]
    if other is not None:
        try:
            check_prompt_identities(other, encoded)
        except ValueError as e:
            raise SystemExit(f"logits-gate: {e}")

    records = []
    for pi, ids in enumerate(encoded):
        cache = make_prompt_cache(model)
        it = generate_step(mx.array(ids), model, prompt_cache=cache)
        steps = _decode_steps(it, a.steps, pi)
        # Second pass teacher-forced on that trajectory to capture the top-1
        # logit per step without sampling feedback (identical context chain).
        cache = make_prompt_cache(model)
        x = mx.array(ids)[None]
        for si in range(a.steps):
            logits = model(x, cache=cache)[:, -1, :]
            top = mx.argmax(logits, -1)
            steps[si]["logit"] = float(
                mx.take_along_axis(logits, top[None, None], -1).item())
            _check_top_matches(top, steps[si]["tok"], pi, si)
            x = mx.array([steps[si]["tok"]])
        records.append({
            "prompt_idx": pi,
            "prompt_len": len(ids),
            "prompt_sha256": prompt_digest(ids),
            "steps": steps,
        })

    result = {"model": a.model, "limit": a.limit, "steps": a.steps,
              "records": records}
    if other is None:
        with open(a.out, "w") as f:
            json.dump(result, f)
    else:
        try:
            write_then_compare(result, other, a.out)
        except ValueError as e:
            raise SystemExit(f"logits-gate: {e}")
    print(json.dumps(result.get("compare", {"wrote": a.out}), indent=1))


if __name__ == "__main__":
    main()
