"""Class balance helpers shared by the SFT and RL dataset builders."""

from __future__ import annotations

import random
from typing import Any


def rebalance(rows: list[dict[str, Any]], pos_frac: float | None, seed: int = 0,
              label_key: str = "label") -> list[dict[str, Any]]:
    """Downsample the majority class so positives make up ``pos_frac`` of the rows.

    ``pos_frac=None`` keeps the natural distribution. Nothing is upsampled: if
    you need more of the minority class, generate more (``am stats`` says how many).
    """
    rng = random.Random(seed)
    if pos_frac is None:
        out = list(rows)
        rng.shuffle(out)
        return out
    if not 0 < pos_frac < 1:
        raise ValueError("pos_frac must be in (0, 1)")
    pos = [r for r in rows if r[label_key] == 1]
    neg = [r for r in rows if r[label_key] == 0]
    if not pos or not neg:
        return list(rows)
    # largest dataset with the requested ratio
    n_pos = min(len(pos), int(len(neg) * pos_frac / (1 - pos_frac)))
    n_neg = min(len(neg), int(round(n_pos * (1 - pos_frac) / pos_frac)))
    out = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    rng.shuffle(out)
    return out
