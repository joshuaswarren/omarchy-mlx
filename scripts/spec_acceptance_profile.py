#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G24: per-step speculative acceptance and quantization token divergence.

Profiles the merged path from PR #3117 - DFlash2 suffix drafting over the
production layerwise mixed weights (oQ3e affine 4/8-bit plus one STQ-4
``pair1-w16-v1`` routed-expert bank bound by ``mlx.omarchy_mixed``) - on one
fixed 2048-token prompt, and separates two claims that the aggregate B/A
tok/s ratio cannot separate:

  A  BF16 plain greedy decode. The reference stream.
  S  the SAME BF16 weights through DFlash2 suffix drafting.
  Q  the layerwise mixed weights through DFlash2 suffix drafting (the merged
     path).

``S`` against ``A`` isolates the speculative machinery: it runs identical
weights through a different decode loop, so any differing token is a defect in
the draft/verify path, never a precision difference. ``Q`` against ``A`` is the
quantization-attributable number and carries the divergence ceiling.

Per-step acceptance is paired per verify round, not divided out of a total.
Each round proposes ``k`` suffix tokens (recorded at the ``propose_suffix``
call) and emits the accepted prefix plus one bonus token, so the round's
acceptance is the number of ``from_draft`` tokens the stream emitted before
that bonus. A round that cannot be paired with a proposal, or that accepts more
than it proposed, fails the run instead of producing a rate.

The prompt-copy and plain-stretch paths are disabled (``prompt_copy=False``,
``gate=False``): both emit tokens without a proposal, which would silently turn
a copy hit into a zero-acceptance round.

Exit codes: 0 the measured divergence is inside the ceiling and the BF16
speculative arm is token-exact; 2 non-finite result; 3 refused (provenance,
device, weights, pairing); 4 the divergence ceiling is exceeded.

Usage:
    python3 scripts/spec_acceptance_profile.py --out profile.json
    python3 scripts/spec_acceptance_profile.py --rule-target --out profile.json
    python3 scripts/spec_acceptance_profile.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "scripts")]
import spec_quant_abba as abba

from omarchy_mlx.dflash2_suffix import MarkovSuffixModel, attach_suffix_model

SCHEMA = "spec-acceptance-profile/1"
DEFAULT_PROMPT_TOKENS = 2048
# The ceiling is a fraction of the emitted stream, so the stream must be long
# enough for one differing token to sit BELOW it: 1/1024 = 0.098% < 0.1%. A
# 64-token stream cannot express the claim at all (one token is already 1.56%).
DEFAULT_STEPS = 1024
DEFAULT_DIVERGENCE_CEILING = 0.001  # 0.1% of the generated stream
EXIT_UNRESOLVED_CEILING = 2
EXIT_REFUSED = 3
EXIT_OVER_CEILING = 4
EXIT_SPECULATIVE_PATH_DEFECT = 5
ARMS = ("A", "S", "Q")


def check_resolution(steps, ceiling):
    """Refuse a ceiling the stream is too short to express.

    ``steps`` tokens give a 1/steps resolution. A ceiling at or below one
    token's share cannot be met OR missed by this run, so the number would be
    a statement about the fixture rather than about divergence.
    """
    finest = 1.0 / int(steps)
    if finest >= ceiling:
        raise ValueError(
            f"--steps {steps} resolves divergence no finer than {finest:.4%}, "
            f"so it cannot show a ceiling of {ceiling:.4%}; use at least "
            f"{math.ceil(1 / ceiling)} steps")


def pair_rounds(flags, proposals):
    """Pair each verify round with the proposal that produced it.

    ``flags`` is one ``from_draft`` boolean per emitted token; index 0 is the
    prefill anchor and belongs to no round. ``proposals`` is one drafted-token
    count per ``propose_suffix`` call, in call order. A round closes on the
    bonus token (the first ``from_draft`` false after index 0), and its
    acceptance is the number of accepted drafts it emitted before that bonus.

    Returns ``(rounds, truncated_tail)`` where each round is a dict of the
    drafted and accepted counts, and ``truncated_tail`` says the stream ended
    inside an accepted run that ``max_tokens`` cut, so its proposal has no
    bonus token and no round.
    """
    if not flags:
        raise ValueError("an empty stream has no round to pair")
    rounds = []
    accepted = 0
    for flag in flags[1:]:
        if flag:
            accepted += 1
            continue
        rounds.append({"accepted": accepted})
        accepted = 0
    truncated_tail = accepted > 0
    used = proposals[: len(rounds)]
    rest = proposals[len(rounds):]
    if rest and not (truncated_tail and len(rest) == 1):
        raise ValueError(
            f"{len(rounds)} verify rounds against {len(proposals)} proposals "
            f"(truncated tail: {truncated_tail})"
        )
    if len(used) != len(rounds):
        raise ValueError(f"{len(rounds)} verify rounds against {len(used)} proposals")
    for index, (round_, drafted) in enumerate(zip(rounds, used)):
        if not 0 <= round_["accepted"] <= drafted:
            raise ValueError(
                f"round {index} accepted {round_['accepted']} of {drafted} drafted tokens"
            )
        round_["drafted"] = int(drafted)
    return rounds, truncated_tail


def acceptance(rounds):
    """Drafted and accepted counts overall, per round position, and per round."""
    if not rounds:
        raise ValueError("no verify round to score")
    drafted = sum(r["drafted"] for r in rounds)
    accepted = sum(r["accepted"] for r in rounds)
    if drafted <= 0:
        raise ValueError("no token was ever drafted")
    width = max(r["drafted"] for r in rounds)
    positions = []
    for position in range(width):
        offered = sum(1 for r in rounds if r["drafted"] > position)
        hits = sum(1 for r in rounds if r["accepted"] > position)
        if offered:
            positions.append({
                "position": position, "offered": offered, "accepted": hits,
                "rate": hits / offered,
            })
    return {
        "rounds": len(rounds),
        "drafted": drafted,
        "accepted": accepted,
        "overall_rate": accepted / drafted,
        "tokens_per_round": 1 + accepted / len(rounds),
        "by_position": positions,
        "per_round": rounds,
    }


def divergence(reference, generated):
    """Tokens that differ from the reference stream, and where the first is."""
    if len(reference) != len(generated):
        raise ValueError(
            f"divergence needs matched streams: {len(reference)} and {len(generated)}"
        )
    if not reference:
        raise ValueError("an empty stream has no divergence")
    differing = [i for i, (a, b) in enumerate(zip(reference, generated)) if a != b]
    return {
        "tokens": len(reference),
        "differing": len(differing),
        "fraction": len(differing) / len(reference),
        "first_differing_index": differing[0] if differing else None,
    }


def build_prompt(target, count, seed, *, rule):
    """The fixed prompt: the rule's own chain, or a seeded id sequence."""
    import numpy as np

    count = int(count)
    vocab = int(target.args.text.vocab_size)
    if count < 2:
        raise ValueError("the prompt needs at least 2 tokens")
    if not rule:
        rng = np.random.default_rng(seed)
        return [int(t) for t in rng.integers(0, vocab, size=count).tolist()]
    table = abba.measure_transitions(target, vocab)
    ids = [1, 2]
    while len(ids) < count:
        ids.append(int(table[ids[-1]]))
    return ids


class ProposalLog:
    """One drafted-token count per verify round, for one arm.

    Two proposal sources exist on the drafting path: the suffix model
    (``propose_suffix``, always taken while 3 or more tokens remain) and the
    neural block (``draft_block``, taken on a shorter tail). Both create
    exactly one verify window, so both append here, in call order.
    """

    def __init__(self):
        self.lengths = []

    def wrap_suffix(self, real):
        def recording(model, context, k):
            drafts = real(model, context, k)
            self.lengths.append(len(drafts))
            return drafts
        return recording

    def wrap_block(self, real):
        def recording(*args, **kwargs):
            drafts = real(*args, **kwargs)
            self.lengths.append(len(drafts))
            return drafts
        return recording


def collect_stream(rows, max_tokens, label):
    """Token ids and ``from_draft`` flags for one decode, in emission order."""
    tokens, flags = [], []
    for row in rows:
        tokens.append(int(row.token))
        flags.append(bool(row.from_draft))
    if len(tokens) != max_tokens:
        raise ValueError(f"{label}: emitted {len(tokens)} tokens, expected {max_tokens}")
    return tokens, flags


def build_result(args, env, text, target_a, layerwise, stq_info, smoke, arms, rule,
                 prompt, verdicts):
    """The receipt. A quantization verdict is present only when arm Q was scored."""
    return {
        "schema": SCHEMA,
        "measurement": "per-round speculative acceptance and token divergence from a "
                       "BF16 plain-greedy baseline on one fixed prompt",
        "environment": env,
        "config": {
            "prompt_tokens": args.prompt_tokens,
            "prompt_sha256": hashlib.sha256(bytes(prompt.tolist())).hexdigest(),
            "max_tokens": args.steps, "seed": args.seed, "rule_target": rule,
            "drafter_fit": "fit_rule over the transition table measured from the dense target"
                           if rule else "MarkovSuffixModel(order=2).fit(prompt)",
            "target": {"hidden_size": text.hidden_size,
                       "num_hidden_layers": text.num_hidden_layers,
                       "vocab_size": text.vocab_size,
                       "weight_dtype": str(target_a.lm_head.weight.dtype)},
            "layerwise": layerwise,
            "mixed": {"stq": stq_info,
                      "affine_predicate": "4-bit dominant, 8-bit lm_head and k/v, gates native",
                      "binder": "mlx.omarchy_mixed.prepare_mixed",
                      "cpu_stq_inverse": bool(smoke)},
            "draft": {"block_size": abba.dflash2_config(
                          text.hidden_size, text.vocab_size)["block_size"],
                      "vocab": abba.DRAFT_VOCAB,
                      "load": "load_dflash2 defaults (quant_bits=8, group_size=64)"},
            "prompt_copy": False, "gate": False,
            "arm_A": "stream_generate(plain_target, prompt, max_tokens)",
            "arm_S": "the same BF16 weights with draft_model and no quantization",
            "arm_Q": "the layerwise mixed weights with draft_model (the merged path)",
            "divergence_ceiling": args.divergence_ceiling,
            "ceiling_resolution": 1.0 / args.steps,
        },
        "arms": arms,
        "pass": verdicts,
        "valid_for_comparison": not smoke,
    }


def write_result(out, result):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


def profile(args):
    env, prov = abba.environment()
    print(env["provenance"]["line"])
    if prov["verified"] != "match":
        print(f"REFUSING TO EMIT NUMBERS: provenance is {prov['verified']}: "
              f"{prov.get('mismatch')}", file=sys.stderr)
        return 3

    import mlx.core as mx
    import numpy as np
    from mlx_lm.generate import stream_generate
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    smoke = mx.default_device().type == mx.cpu
    if smoke and os.environ.get("MLX_TEST_UPSTREAM_CPU") != "1":
        print("GPU required (MLX_TEST_UPSTREAM_CPU=1 is for CI only)", file=sys.stderr)
        return 3
    if smoke and hasattr(mx.fast, "stq_decode") and getattr(mx.fast.stq_decode, "_omarchy_real", True):
        print("CPU smoke mode requires upstream MLX (no real stq_decode)", file=sys.stderr)
        return 3
    if not smoke and not hasattr(mx.fast, "stq_decode"):
        print("REFUSING TO EMIT NUMBERS: this MLX build has no mx.fast.stq_decode; "
              "use a build containing PR #3048 or newer", file=sys.stderr)
        return 3
    if smoke:
        abba.install_stq_cpu_inverse(mx, np)

    dtype = mx.float32 if smoke else mx.bfloat16
    rule = bool(args.rule_target)
    target_a = abba.build_target(args.seed, dtype, rule=rule)
    target_s = abba.build_target(args.seed, dtype, rule=rule)
    target_q = abba.build_target(args.seed, dtype, rule=rule)
    for name, other in (("S", target_s), ("Q", target_q)):
        if not abba.same_weights(target_a, other):
            print(f"REFUSING TO EMIT NUMBERS: arm {name} did not build identical weights",
                  file=sys.stderr)
            return 3

    stq_path = abba.find_stq_path(target_q)
    stq_info = abba.apply_layerwise_mixed(target_q, stq_path)
    layerwise = abba.layerwise_summary(target_q)
    if layerwise["bits"] != [4, 8] or layerwise["lm_head_bits"] != 8:
        print(f"Unexpected layerwise quantization: {layerwise}", file=sys.stderr)
        return 3
    if not layerwise["stq_modules"] or stq_path not in layerwise["stq_modules"]:
        print(f"STQ bank {stq_path} was not bound: {layerwise['stq_modules']}", file=sys.stderr)
        return 3

    tokenizer = abba.make_tokenizer(TokenizerWrapper)
    prompt_ids = build_prompt(target_a, args.prompt_tokens, args.seed, rule=rule)
    prompt = mx.array(prompt_ids)
    text = target_a.args.text

    with tempfile.TemporaryDirectory() as tmp:
        draft, draft_vocab = abba.build_drafter(target_q, Path(tmp))
        vocab = int(text.vocab_size)
        if rule:
            # The drafter learns the transitions MEASURED from the dense
            # target, so a quantized weight change that moved one fails the
            # token comparison instead of being assumed away.
            table = abba.measure_transitions(target_a, vocab)
            suffix = MarkovSuffixModel().fit_rule(lambda _left, right: table[right], vocab)
        else:
            suffix = MarkovSuffixModel().fit(prompt.tolist())
        attach_suffix_model(draft, suffix)
        spec = {"draft_model": draft, "draft_vocab": draft_vocab,
                "prompt_copy": False, "gate": False}

        import omarchy_mlx.dflash2_suffix as suffix_mod

        # One wrapper per arm, installed on the pristine functions and removed
        # after the arm: a wrapper installed over the previous arm's wrapper
        # would append that arm's proposals to the wrong log.
        real_suffix = suffix_mod.propose_suffix
        real_block = draft.draft_block
        streams, logs = {}, {}
        try:
            for arm, target, extra in (("A", target_a, {}), ("S", target_s, spec),
                                      ("Q", target_q, spec)):
                log = ProposalLog()
                draft.draft_block = log.wrap_block(real_block)
                suffix_mod.propose_suffix = log.wrap_suffix(real_suffix)
                try:
                    rows = stream_generate(target, tokenizer, prompt, max_tokens=args.steps, **extra)
                    tokens, flags = collect_stream(rows, args.steps, arm)
                finally:
                    draft.draft_block = real_block
                    suffix_mod.propose_suffix = real_suffix
                streams[arm], logs[arm] = (tokens, flags), log.lengths
                print(f"arm {arm}: {len(tokens)} tokens, {len(log.lengths)} proposals")
        finally:
            suffix_mod.propose_suffix = real_suffix
            draft.draft_block = real_block

        if logs["A"]:
            print(f"REFUSING TO EMIT NUMBERS: arm A proposed {len(logs['A'])} times",
                  file=sys.stderr)
            return 3

    reference = streams["A"][0]
    arms = {"A": {"tokens_sha256": hashlib.sha256(bytes(reference)).hexdigest()}}

    def score(arm):
        rounds, truncated = pair_rounds(streams[arm][1], logs[arm])
        return {
            "tokens_sha256": hashlib.sha256(bytes(streams[arm][0])).hexdigest(),
            "divergence_vs_a": divergence(reference, streams[arm][0]),
            "acceptance": acceptance(rounds),
            "truncated_tail": truncated,
        }

    # The same-weights arm is scored and judged FIRST. A defect in the draft
    # and verify loop is a different claim from a quantization loss, and it
    # gets its own exit code so the leg can fail on it instead of recording a
    # negative result. When S diverges, Q is never scored and no quantization
    # verdict reaches the receipt.
    arms["S"] = score("S")
    spec_exact = arms["S"]["divergence_vs_a"]["differing"] == 0
    if not spec_exact:
        result = build_result(
            args, env, text, target_a, layerwise, stq_info, smoke, arms, rule, prompt,
            {"speculative_path_is_token_exact": False})
        write_result(args.out, result)
        print(f"divergence S vs A: {arms['S']['divergence_vs_a']['differing']}"
              f"/{arms['S']['divergence_vs_a']['tokens']}, "
              f"acceptance {arms['S']['acceptance']['overall_rate']:.4f} "
              f"over {arms['S']['acceptance']['rounds']} rounds")
        print("SPECULATIVE PATH DEFECT: the same BF16 weights through DFlash2 "
              "diverged from plain BF16 greedy decode, so the draft/verify loop is "
              "not token-exact. Arm Q was not scored and no quantization verdict was "
              "written: fix the loop before measuring quantization.", file=sys.stderr)
        return EXIT_SPECULATIVE_PATH_DEFECT

    arms["Q"] = score("Q")
    under_ceiling = arms["Q"]["divergence_vs_a"]["fraction"] < args.divergence_ceiling
    result = build_result(
        args, env, text, target_a, layerwise, stq_info, smoke, arms, rule, prompt,
        {"speculative_path_is_token_exact": True,
         "quantization_divergence_under_ceiling": under_ceiling})
    bad = list(abba.nonfinite_paths(result))
    if bad:
        print(f"REFUSING TO EMIT NUMBERS: non-finite values at {bad}", file=sys.stderr)
        return EXIT_UNRESOLVED_CEILING
    write_result(args.out, result)
    for arm in ("S", "Q"):
        entry = arms[arm]
        print(f"divergence {arm} vs A: {entry['divergence_vs_a']['differing']}"
              f"/{entry['divergence_vs_a']['tokens']}"
              f" ({entry['divergence_vs_a']['fraction']:.6f}), "
              f"acceptance {entry['acceptance']['overall_rate']:.4f} "
              f"over {entry['acceptance']['rounds']} rounds")
    if not under_ceiling:
        print(f"REFUSING THE ATTRIBUTION: quantized divergence "
              f"{arms['Q']['divergence_vs_a']['fraction']:.6f} is outside the "
              f"{args.divergence_ceiling} ceiling", file=sys.stderr)
        return EXIT_OVER_CEILING
    return 0


def self_test():
    assert divergence([1, 2, 3], [1, 2, 3])["differing"] == 0
    d = divergence([1, 2, 3, 4], [1, 5, 3, 6])
    assert d["differing"] == 2 and d["fraction"] == 0.5 and d["first_differing_index"] == 1
    try:
        divergence([1, 2], [1])
        raise AssertionError("unmatched streams must be refused")
    except ValueError:
        pass

    # anchor, two accepted, bonus, one accepted, bonus
    flags = [False, True, True, False, True, False]
    rounds, truncated = pair_rounds(flags, [3, 3])
    assert rounds == [{"accepted": 2, "drafted": 3}, {"accepted": 1, "drafted": 3}]
    assert not truncated

    # the stream ends inside an accepted run: its proposal has no bonus token
    rounds, truncated = pair_rounds([False, True, True, False, True], [2, 3])
    assert rounds == [{"accepted": 2, "drafted": 2}] and truncated

    # a legitimate zero-acceptance round: the anchor, then one bonus token
    rounds, truncated = pair_rounds([False, False], [3])
    assert rounds == [{"accepted": 0, "drafted": 3}] and not truncated

    # A 64-token stream cannot express a 0.1% ceiling: one token is 1.56%.
    check_resolution(1024, 0.001)
    check_resolution(4096, 0.001)
    for steps in (64, 100, 1000):
        try:
            check_resolution(steps, 0.001)
            raise AssertionError(f"{steps} steps must not resolve a 0.1% ceiling")
        except ValueError:
            pass

    for flags, proposals in (
        ([False, True, False], []),             # a round no proposal explains
        ([False, False], [3, 3]),                # a proposal that closed no round
        ([False, True, True, True, False], [1]),  # accepted more than proposed
        ([], [1]),
    ):
        try:
            pair_rounds(flags, proposals)
            raise AssertionError(f"unpairtable round accepted: {flags} {proposals}")
        except ValueError:
            pass

    score = acceptance([{"accepted": 2, "drafted": 3}, {"accepted": 0, "drafted": 3}])
    assert score["rounds"] == 2 and score["drafted"] == 6 and score["accepted"] == 2
    assert math.isclose(score["overall_rate"], 2 / 6)
    assert math.isclose(score["tokens_per_round"], 2.0)
    assert [p["rate"] for p in score["by_position"]] == [0.5, 0.5, 0.0]
    try:
        acceptance([{"accepted": 0, "drafted": 0}])
        raise AssertionError("a round that drafted nothing cannot produce a rate")
    except ValueError:
        pass

    class FakeDrafter:
        block_size = 8

        def __init__(self):
            self.calls = 0

        def draft_block(self, anchor, ctx, cache, model, block_size, *args, **kwargs):
            self.calls += 1
            return [0] * (block_size - 1)

    log = ProposalLog()
    wrapped = log.wrap_suffix(lambda model, context, k: list(range(k)))
    assert wrapped(None, [1], 4) == [0, 1, 2, 3]
    fake = FakeDrafter()
    block = log.wrap_block(fake.draft_block)
    block(5, None, [], None, 5)
    assert log.lengths == [4, 4], log.lengths
    assert fake.calls == 1 and fake.draft_block.__name__ == 'draft_block', "the original must survive"
    print("self-test: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS,
                        help="fixed prompt length in tokens (default: 2048)")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="emitted tokens per arm, prompt excluded (default: 1024: "
                             "the shortest stream that can resolve a 0.1%% ceiling)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rule-target", action="store_true",
                        help="use the argmax-exact rule target instead of the random fixture")
    parser.add_argument("--divergence-ceiling", type=float, default=DEFAULT_DIVERGENCE_CEILING,
                        help="largest acceptable quantized-token divergence fraction "
                             "(default: 0.001 = 0.1%%)")
    parser.add_argument("--out", type=Path, help="write the full JSON result here")
    parser.add_argument("--self-test", action="store_true", help="offline checks, no mlx or model")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.out is None:
        parser.error("--out is required")
    if args.prompt_tokens < 2:
        parser.error("--prompt-tokens must be at least 2")
    if not math.isfinite(args.divergence_ceiling) or not 0 < args.divergence_ceiling <= 1:
        parser.error("--divergence-ceiling must be in (0, 1]")
    try:
        check_resolution(args.steps, args.divergence_ceiling)
    except ValueError as exc:
        parser.error(str(exc))
    return profile(args)


if __name__ == "__main__":
    sys.exit(main())
