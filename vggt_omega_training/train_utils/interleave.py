"""Interleave the paired and video training loaders by consumed-sample fraction.

Each step draws from the loader that has consumed the smaller fraction of its epoch, so both
finish together despite variable video batch sizes. It is deterministic, so all DDP ranks agree.
"""

from __future__ import annotations

from typing import Iterator, Optional, Tuple


def interleave_by_sample_count(
    loader_a,
    total_a: Optional[int],
    loader_b,
    total_b: Optional[int],
    label_a: str = "a",
    label_b: str = "b",
) -> Iterator[Tuple[str, dict]]:
    """Yield ``(label, batch)``, drawing from whichever loader has consumed less of its total.

    Ties favor ``loader_a``; when one is exhausted the other continues. If one loader is
    absent, the other is iterated alone.

    Args:
        loader_a, loader_b: Iterables of batch dicts (``images`` first dim = batch size), or None.
        total_a, total_b: Per-rank sample totals for the epoch; ``None``/0 means absent.
        label_a, label_b: Labels attached to yielded batches.
    """
    has_a = loader_a is not None and (total_a or 0) > 0
    has_b = loader_b is not None and (total_b or 0) > 0

    if not has_a and not has_b:
        return
    if has_a and not has_b:
        for batch in loader_a:
            yield label_a, batch
        return
    if has_b and not has_a:
        for batch in loader_b:
            yield label_b, batch
        return

    iter_a = iter(loader_a)
    iter_b = iter(loader_b)
    consumed_a = 0
    consumed_b = 0
    exhausted_a = False
    exhausted_b = False

    while not (exhausted_a and exhausted_b):
        # Deficit rule: draw from whichever source has consumed the smaller
        # fraction of its total so far (ties favor a). An exhausted source is
        # never chosen while the other still has data.
        frac_a = consumed_a / total_a if not exhausted_a else float("inf")
        frac_b = consumed_b / total_b if not exhausted_b else float("inf")
        draw_a = frac_a <= frac_b

        if draw_a:
            try:
                batch = next(iter_a)
            except StopIteration:
                exhausted_a = True
                continue
            consumed_a += batch["images"].shape[0]
            yield label_a, batch
        else:
            try:
                batch = next(iter_b)
            except StopIteration:
                exhausted_b = True
                continue
            consumed_b += batch["images"].shape[0]
            yield label_b, batch
