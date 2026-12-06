"""Small CTC decoders and edit-distance helpers for the parity tests."""

from __future__ import annotations

import math

import numpy as np


def greedy_ids(logits: np.ndarray, blank: int = 0) -> list[int]:
    """Argmax per frame, collapse repeats, drop blanks."""
    ids = []
    previous = None
    for token in logits.argmax(axis=-1):
        token = int(token)
        if token != previous and token != blank:
            ids.append(token)
        previous = token
    return ids


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    high = max(a, b)
    low = min(a, b)
    return high + math.log1p(math.exp(low - high))


def beam_search_ids(
    logits: np.ndarray, beam_size: int = 30, blank: int = 0
) -> list[int]:
    """CTC prefix beam search without an external language model."""
    if beam_size < 1:
        raise ValueError("beam_size must be at least 1")

    logits = np.asarray(logits, dtype=np.float64)
    log_probs = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)

    # prefix -> [log P(prefix ending in blank), log P(prefix ending in token)]
    beams = {(): [0.0, -math.inf]}

    for frame in log_probs:
        next_beams = {}
        for prefix, (p_blank, p_nonblank) in beams.items():
            p_total = _log_add(p_blank, p_nonblank)
            last = prefix[-1] if prefix else None

            for token in range(frame.shape[0]):
                p_token = float(frame[token])
                if token == blank:
                    entry = next_beams.setdefault(
                        prefix, [-math.inf, -math.inf]
                    )
                    entry[0] = _log_add(entry[0], p_total + p_token)
                elif token == last:
                    entry = next_beams.setdefault(
                        prefix, [-math.inf, -math.inf]
                    )
                    entry[1] = _log_add(entry[1], p_nonblank + p_token)

                    new_prefix = prefix + (token,)
                    entry = next_beams.setdefault(
                        new_prefix, [-math.inf, -math.inf]
                    )
                    entry[1] = _log_add(entry[1], p_blank + p_token)
                else:
                    new_prefix = prefix + (token,)
                    entry = next_beams.setdefault(
                        new_prefix, [-math.inf, -math.inf]
                    )
                    entry[1] = _log_add(entry[1], p_total + p_token)

        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: _log_add(*item[1]),
                reverse=True,
            )[:beam_size]
        )

    best_prefix = max(beams, key=lambda prefix: _log_add(*beams[prefix]))
    return [int(token) for token in best_prefix]


def edit_distance(a: list[int], b: list[int]) -> int:
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        current = [i]
        for j, token_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (token_a != token_b),
                )
            )
        previous = current
    return previous[-1]


def distance_and_rate(
    predicted: list[int], reference: list[int]
) -> tuple[int, float]:
    distance = edit_distance(predicted, reference)
    if not reference:
        return distance, 0.0
    rate = min(distance, len(reference)) / len(reference)
    return distance, rate
