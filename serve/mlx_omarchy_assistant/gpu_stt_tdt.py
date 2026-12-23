# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Batched greedy TDT decoding for the GPU speech-recognition worker.

mlx-audio's ``ParakeetTDT.decode`` runs one GPU round-trip per frame: a
compiled LSTM-plus-joint step followed by ``mx.eval`` and two ``int()`` host
syncs, for every frame the decoder visits. On the pinned mlx-audio 0.5.6 and
current 0.6.3 the loop is identical. That loop is host-bound: hundreds of
small dependent calls each paying a full device round-trip.

The decoder state (token embedding and LSTM) only changes when a token is
emitted, so the joint network over a whole tail of frames can be evaluated
in one batched call against the fixed decoder state, argmaxed once, and
walked on the host. Per emitted token that is one decoder step, one batched
joint, and one sync, instead of one sync per frame.

The contract is exact: the same argmax over the same logits in the same
order, the same duration walk including the ``max_symbols`` cap, and the
same AlignedToken construction. ``tests/test_serve_assistant_gpu_stt_tdt.py``
asserts token-for-token equality against the reference loop.
"""

from __future__ import annotations

import numpy as np


def supports(model: object) -> bool:
    """True only for ParakeetTDT-shaped models with a TDT decoding config."""
    return (
        hasattr(model, "encoder")
        and hasattr(model, "joint")
        and hasattr(model, "durations")
        and hasattr(model, "blank_id")
        and hasattr(model, "vocabulary")
        and hasattr(model, "encoder_config")
        and hasattr(model, "preprocessor_config")
        and hasattr(model, "_make_initial_decoder_state")
        and hasattr(getattr(model, "decoder", None), "prediction")
        and getattr(model, "durations", None) is not None
    )


def fast_tdt_decode(model, mel, window: int = 32) -> object:
    """Greedy TDT decode of one mel, exact-equivalent to ParakeetTDT.decode.

    ``mel`` is ``[T, mel_dim]`` or ``[1, T, mel_dim]``; the result is the
    single ``AlignedResult`` for batch entry 0. ``window`` is the number of
    tail frames batched per joint call: 0 batches the whole remaining tail
    (fewest syncs, most recomputed frames), 1 degenerates to the reference's
    per-frame batching. The visited frames and the output are identical for
    every window size.
    """
    import mlx.core as mx

    from mlx_audio.stt.models.nemo.alignment import (
        AlignedToken,
        sentences_to_result,
        tokens_to_sentences,
    )
    from mlx_audio.stt.models.parakeet import tokenizer

    window = int(window)
    if window < 1:
        raise ValueError("window must be a positive frame count")

    batch_size = mel.shape[0]
    if len(mel.shape) == 2:
        batch_size = 1
        mel = mx.expand_dims(mel, 0)
    if batch_size != 1:
        raise ValueError("fast_tdt_decode decodes one batch entry; got "
                         f"batch_size={batch_size}")

    batch_features, lengths = model.encoder(mel)
    mx.eval(batch_features, lengths)
    features = batch_features[0:1]
    max_length = int(lengths[0])

    vocabulary = model.vocabulary
    blank_id = model.blank_id
    durations = model.durations
    max_symbols = model.max_symbols
    subsampling = model.encoder_config.subsampling_factor
    sample_rate = model.preprocessor_config.sample_rate
    hop_length = model.preprocessor_config.hop_length

    hypothesis: list[AlignedToken] = []
    last_token = blank_id
    dec_state = model._make_initial_decoder_state(1, features.dtype)
    time = 0
    new_symbols = 0

    while time < max_length:
        # One decoder step per segment: the step's output depends only on
        # the current token and state, never on the frame.
        current_token = mx.array([[last_token]], dtype=mx.int32)
        embedded = model.decoder.prediction["embed"](current_token)
        blank_mask = mx.expand_dims(current_token == blank_id, axis=-1)
        embedded = mx.where(blank_mask, mx.zeros_like(embedded), embedded)
        decoder_output, (hidden_out, cell_out) = model.decoder.prediction[
            "dec_rnn"](embedded, dec_state)
        decoder_output = decoder_output.astype(features.dtype)
        hidden_out = hidden_out.astype(features.dtype)
        cell_out = cell_out.astype(features.dtype)
        mx.eval(decoder_output, hidden_out, cell_out)

        adopted = False
        # The reference loop consults exactly the frames the duration walk
        # lands on: after a blank frame with duration d it re-enters at
        # time + d, never at the skipped frames in between. The joint runs
        # over ``window``-frame slices of that walk with the segment's fixed
        # decoder state, so the visited positions, timestamps and output
        # match the reference exactly while the per-frame syncs collapse
        # into one per window.
        while time < max_length and not adopted:
            win_end = min(time + window, max_length)
            logits = model.joint(features[:, time:win_end, :], decoder_output)
            pred_ids = mx.argmax(logits[0, :, 0, : blank_id + 1], axis=-1)
            decisions = mx.argmax(logits[0, :, 0, blank_id + 1 :], axis=-1)
            mx.eval(pred_ids, decisions)
            pred_host = np.asarray(pred_ids).tolist()
            decision_host = np.asarray(decisions).tolist()

            win_start = time
            while time < win_end:
                local = time - win_start
                duration_i = durations[decision_host[local]]
                if pred_host[local] != blank_id:
                    last_token = pred_host[local]
                    dec_state = (hidden_out, cell_out)
                    if not tokenizer.is_special_token(last_token, vocabulary):
                        hypothesis.append(AlignedToken(
                            last_token,
                            start=time * subsampling / sample_rate * hop_length,
                            duration=duration_i * subsampling / sample_rate
                            * hop_length,
                            text=tokenizer.decode([last_token], vocabulary),
                        ))
                    adopted = True
                time += duration_i
                new_symbols += 1
                if duration_i != 0:
                    new_symbols = 0
                elif max_symbols is not None and max_symbols <= new_symbols:
                    time += 1
                    new_symbols = 0
                if adopted:
                    break

    return sentences_to_result(tokens_to_sentences(hypothesis))


def fused_tdt_decode(model, mel, window: int = 8) -> object:
    """Greedy TDT decode of one mel, exact-equivalent to ParakeetTDT.decode.

    ``mel`` is ``[T, mel_dim]`` or ``[1, T, mel_dim]``; the result is the
    single ``AlignedResult`` for batch entry 0. ``sparse_tdt_decode`` and
    ``fast_tdt_decode`` each still pay two device calls per emitted token -
    the decoder step, then the windowed joint - which is what left the
    decoder stage at ~38 percent of request_total on the jwm2 stage table.
    This variant fuses the whole emission cycle into one compiled graph:
    embed + dec_rnn, then the joint over the next ``window`` candidate
    frames against the new decoder output, both argmaxes stacked. One
    ``mx.eval`` and one host read per emission. The encoder-side joint
    projection ``joint.enc`` is decoder-state independent, so it is hoisted
    once per clip; a window that exhausts on blanks leaves the decoder
    state untouched and continues with a joint-only call that skips the
    RNN entirely.

    Visited positions, emitted tokens, the ``max_symbols`` cap and the
    AlignedToken fields all match the reference bit for bit: entries past
    an in-window emission were evaluated against the previous decoder
    output and are recomputed from the new position, so the walk consumes
    only entries the reference itself would have consulted. The windowed
    joint evaluates the same slice-shaped inputs ``sparse_tdt_decode``
    issues, so the bf16 near-tie disclosure there applies unchanged.
    ``window`` defaults to 8; every positive value walks identically.
    """
    import mlx.core as mx

    from mlx_audio.stt.models.nemo.alignment import (
        AlignedToken,
        sentences_to_result,
        tokens_to_sentences,
    )
    from mlx_audio.stt.models.parakeet import tokenizer

    if len(mel.shape) == 2:
        mel = mx.expand_dims(mel, 0)

    batch_features, lengths = model.encoder(mel)
    mx.eval(batch_features, lengths)
    features = batch_features[0:1]
    max_length = int(lengths[0])

    vocabulary = model.vocabulary
    blank_id = model.blank_id
    durations = model.durations
    max_symbols = model.max_symbols
    subsampling = model.encoder_config.subsampling_factor
    sample_rate = model.preprocessor_config.sample_rate
    hop_length = model.preprocessor_config.hop_length

    # The encoder-side joint projection is decoder-state independent, so it
    # is computed once per clip instead of inside every emission call.
    enc_proj = model.joint.enc(features)
    mx.eval(enc_proj)

    def _joint(decoder_output, enc_slice):
        pred = model.joint.pred(decoder_output)
        x = mx.expand_dims(enc_slice, 2) + mx.expand_dims(pred, 1)
        for layer in model.joint.joint_net:
            x = layer(x)
        preds = mx.argmax(x[0, :, 0, : blank_id + 1], axis=-1)
        decs = mx.argmax(x[0, :, 0, blank_id + 1 :], axis=-1)
        return mx.stack([preds, decs], axis=-1)

    def _step_and_joint(current_token, hidden, cell, enc_slice):
        embedded = model.decoder.prediction["embed"](current_token)
        blank_mask = mx.expand_dims(current_token == blank_id, axis=-1)
        embedded = mx.where(blank_mask, mx.zeros_like(embedded), embedded)
        decoder_output, (hidden_out, cell_out) = model.decoder.prediction[
            "dec_rnn"](embedded, (hidden, cell))
        decoder_output = decoder_output.astype(features.dtype)
        hidden_out = hidden_out.astype(features.dtype)
        cell_out = cell_out.astype(features.dtype)
        return _joint(decoder_output, enc_slice), hidden_out, cell_out, decoder_output

    step_and_joint = mx.compile(_step_and_joint)
    joint_only = mx.compile(_joint)

    hypothesis: list[AlignedToken] = []
    last_token = blank_id
    dec_state = model._make_initial_decoder_state(1, features.dtype)
    window = max(int(window or 0), 1)
    time = 0
    new_symbols = 0
    decoder_output = None

    while time < max_length:
        win_start = time
        win_end = min(win_start + window, max_length)
        enc_slice = enc_proj[:, win_start:win_end]
        if decoder_output is None:
            both, hidden, cell, decoder_output = step_and_joint(
                mx.array([[last_token]], dtype=mx.int32),
                dec_state[0],
                dec_state[1],
                enc_slice,
            )
        else:
            # The previous window left the decoder state untouched, so the
            # cached decoder output still applies and the RNN is skipped.
            # hidden/cell already hold the out-state of the step that
            # produced decoder_output - the next emission must commit that,
            # not the step's (older) input state.
            both = joint_only(decoder_output, enc_slice)
        mx.eval(both, hidden, cell)
        walk = np.asarray(both).tolist()
        while time < win_end:
            pred_token_i, decision_i = walk[time - win_start]
            duration_i = durations[decision_i]
            if pred_token_i != blank_id:
                last_token = pred_token_i
                dec_state = (hidden, cell)
                decoder_output = None
                if not tokenizer.is_special_token(last_token, vocabulary):
                    hypothesis.append(AlignedToken(
                        last_token,
                        start=time * subsampling / sample_rate * hop_length,
                        duration=duration_i * subsampling / sample_rate
                        * hop_length,
                        text=tokenizer.decode([last_token], vocabulary),
                    ))
                # Entries past this point carry the previous decoder
                # output; the next call re-derives them under the new one.
                time += duration_i
                new_symbols += 1
                if duration_i != 0:
                    new_symbols = 0
                elif max_symbols is not None and max_symbols <= new_symbols:
                    time += 1
                    new_symbols = 0
                break
            time += duration_i
            new_symbols += 1
            if duration_i != 0:
                new_symbols = 0
            elif max_symbols is not None and max_symbols <= new_symbols:
                time += 1
                new_symbols = 0

    return sentences_to_result(tokens_to_sentences(hypothesis))


def sparse_tdt_decode(model, mel, window: int = 0) -> object:
    """Greedy TDT decode of one mel, exact-equivalent to ParakeetTDT.decode.

    ``mel`` is ``[T, mel_dim]`` or ``[1, T, mel_dim]``; the result is the
    single ``AlignedResult`` for batch entry 0. Where ``fast_tdt_decode``
    cuts syncs by re-evaluating the joint over tail frames the duration
    walk skips (a recompute tax that measured net-negative on G14C), this
    variant keeps the reference's per-frame walk but stops paying the two
    costs it needlessly repeats:

    1. The embed + LSTM decoder step depends only on (last_token, state),
       which change only on emission. For non-emitting frames the next
       step's decoder output is identical to the cached one, so embed +
       RNN run once per emitted token instead of once per visited frame.
    2. pred/duration argmaxes are stacked into one array, so each frame
       costs one ``mx.eval`` and one host read instead of one eval plus
       two ``int()`` reads.

    Visited positions, emitted tokens, the ``max_symbols`` cap and the
    AlignedToken fields all match the reference bit for bit.

    ``window > 0`` batches the joint itself: one joint call covers the
    next ``window`` visited-frame candidates against the cached decoder
    output, argmaxed once, so a stretch of non-emitting frames costs one
    sync per window instead of one per frame. The walk consumes entries
    only for frames the reference would consult; at the first emission
    the rest of the window is stale (its logits used the old decoder
    output) and is recomputed from the new time, which is what keeps the
    visited positions exact. The waste is at most ``window`` extra joint
    calls per emitted token - small matmuls against the per-frame device
    round-trip they save. In exact arithmetic the consumed entries are
    the reference's own logits; bf16 batched matmuls may reduce in a
    different order than single-frame calls, so near-tie argmaxes can
    flip as they already can in ``fast_tdt_decode`` (same disclosure as
    the ``on`` mode). ``window`` defaults to 0: the exact per-frame walk.
    """
    import mlx.core as mx

    from mlx_audio.stt.models.nemo.alignment import (
        AlignedToken,
        sentences_to_result,
        tokens_to_sentences,
    )
    from mlx_audio.stt.models.parakeet import tokenizer

    if len(mel.shape) == 2:
        mel = mx.expand_dims(mel, 0)

    batch_features, lengths = model.encoder(mel)
    mx.eval(batch_features, lengths)
    features = batch_features[0:1]
    max_length = int(lengths[0])

    vocabulary = model.vocabulary
    blank_id = model.blank_id
    durations = model.durations
    max_symbols = model.max_symbols
    subsampling = model.encoder_config.subsampling_factor
    sample_rate = model.preprocessor_config.sample_rate
    hop_length = model.preprocessor_config.hop_length

    def _joint_step(feature, decoder_output):
        logits = model.joint(feature, decoder_output)
        pred = mx.argmax(logits[0, 0, :, : blank_id + 1]).astype(mx.int32)
        decision = mx.argmax(logits[0, 0, :, blank_id + 1 :]).astype(mx.int32)
        return mx.stack([pred, decision])

    joint_step = mx.compile(_joint_step)

    hypothesis: list[AlignedToken] = []
    last_token = blank_id
    dec_state = model._make_initial_decoder_state(1, features.dtype)
    decoder_output = None
    pending_state = dec_state
    time = 0
    new_symbols = 0

    window = max(int(window or 0), 0)

    def _emit(pred_token_i, time_i, duration_i):
        """Emission bookkeeping shared by both walks (caller advances time)."""
        nonlocal last_token, dec_state, decoder_output
        last_token = pred_token_i
        dec_state = pending_state
        decoder_output = None
        if not tokenizer.is_special_token(last_token, vocabulary):
            hypothesis.append(AlignedToken(
                last_token,
                start=time_i * subsampling / sample_rate * hop_length,
                duration=duration_i * subsampling / sample_rate
                * hop_length,
                text=tokenizer.decode([last_token], vocabulary),
            ))

    while time < max_length:
        if decoder_output is None:
            current_token = mx.array([[last_token]], dtype=mx.int32)
            embedded = model.decoder.prediction["embed"](current_token)
            blank_mask = mx.expand_dims(current_token == blank_id, axis=-1)
            embedded = mx.where(blank_mask, mx.zeros_like(embedded), embedded)
            decoder_output, (hidden_out, cell_out) = model.decoder.prediction[
                "dec_rnn"](embedded, dec_state)
            decoder_output = decoder_output.astype(features.dtype)
            hidden_out = hidden_out.astype(features.dtype)
            cell_out = cell_out.astype(features.dtype)
            mx.eval(decoder_output, hidden_out, cell_out)
            pending_state = (hidden_out, cell_out)

        if window:
            win_start = time
            win_end = min(win_start + window, max_length)
            logits = model.joint(features[:, win_start:win_end, :], decoder_output)
            pred_ids = mx.argmax(logits[0, :, 0, : blank_id + 1], axis=-1)
            decisions = mx.argmax(logits[0, :, 0, blank_id + 1 :], axis=-1)
            both = mx.stack([pred_ids, decisions], axis=-1)
            mx.eval(both)
            walk = np.asarray(both).tolist()
            # Absolute-frame indexing: a blank with duration 0 leaves time
            # unchanged, and the reference re-consults the same frame's joint
            # slice until the max_symbols cap advances it. Indexing by offset
            # would read the next frame's entry after a stall, so index by
            # `time - win_start` like fast_tdt_decode does - exact by
            # construction.
            while time < win_end:
                pred_token_i, decision_i = walk[time - win_start]
                duration_i = durations[decision_i]
                if pred_token_i != blank_id:
                    _emit(pred_token_i, time, duration_i)
                    time += duration_i
                    new_symbols += 1
                    if duration_i != 0:
                        new_symbols = 0
                    elif max_symbols is not None and max_symbols <= new_symbols:
                        time += 1
                        new_symbols = 0
                    break  # later entries used the stale decoder output
                time += duration_i
                new_symbols += 1
                if duration_i != 0:
                    new_symbols = 0
                elif max_symbols is not None and max_symbols <= new_symbols:
                    time += 1
                    new_symbols = 0
            continue

        both = joint_step(features[:, time : time + 1], decoder_output)
        mx.eval(both)
        pred_token_i, decision_i = np.asarray(both).tolist()
        duration_i = durations[decision_i]

        if pred_token_i != blank_id:
            _emit(pred_token_i, time, duration_i)
        time += duration_i
        new_symbols += 1
        if duration_i != 0:
            new_symbols = 0
        elif max_symbols is not None and max_symbols <= new_symbols:
            time += 1
            new_symbols = 0

    return sentences_to_result(tokens_to_sentences(hypothesis))
