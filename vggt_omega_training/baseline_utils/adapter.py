"""PairedVideoAdapter: runs a paired-image CD model (RSCD, C-3PO, TERDNet, ...) on video-session batches.

It pairs frames across the two sessions, calls the model's ``predict_pair`` and returns
per-frame predictions with the same contract as ``Argos.forward``.
"""

from __future__ import annotations

import logging
from typing import Optional, Protocol, runtime_checkable

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Optional hooks a wrapped model may implement to use its native training recipe
# (loss, optimizer, scheduler, gradient-clip target) through train_cd.py.
_OPTIONAL_RECIPE_HOOKS = ("build_loss", "build_optimizer", "build_scheduler", "clip_target")


@runtime_checkable
class PairedImageModel(Protocol):
    """Interface a per-baseline wrapper must implement to be usable inside
    :class:`PairedVideoAdapter`. Nothing here is baseline-specific."""

    def predict_pair(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> torch.Tensor:
        """Predict change for a batch of pairs; frame_b is the query and the prediction is on its grid.

        Args:
            frame_a, frame_b: (P, 3, H, W) image batches.

        Returns:
            (P, H, W) change logits, or (P, K, H, W) for deep-supervised models (last entry is
            the primary prediction).
        """
        ...


class PairedVideoAdapter(nn.Module):
    """Run a paired-image model on a (B, N, 3, H, W) session batch; returns ``change_logits``/``change_prob``.

    Pairing: without ``match_index``, slot i of session A pairs with slot num_session_a + i
    (requires equal session sizes, as in Argos-CD-HSSD); with ``match_index`` (N,) or (B, N),
    each slot pairs with its given counterpart.

    Args:
        directions: Identity pairing only. "both" (default) predicts both sessions; "t1_only"
            predicts session B and "t0_only" session A, leaving the other at logit 0.
        chunk_size: Pairs per ``predict_pair`` call.

    If ``predict_pair`` returns (P, K, H, W), ``change_logits_seq`` (B, N, K, H, W) is also returned.
    """

    def __init__(
        self,
        paired_model: PairedImageModel,
        chunk_size: int = 8,
        directions: str = "both",
    ) -> None:
        super().__init__()
        if directions == "query_only":
            logger.warning(
                "PairedVideoAdapter: directions='query_only' is a deprecated alias for "
                "'t1_only'; please update the config."
            )
            directions = "t1_only"
        if directions not in ("both", "t0_only", "t1_only"):
            raise ValueError(
                f"directions must be 'both', 't0_only', or 't1_only', got {directions!r}"
            )
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        # Registered as a submodule, so parameters/.to()/state_dict see through to it.
        self.paired_model = paired_model
        self.chunk_size = chunk_size
        self.directions = directions

    # -- optional-hook passthrough -------------------------------------
    def __getattr__(self, name):
        """Forward the four optional native-recipe hooks to the wrapped
        model, so ``hasattr(adapter, "build_loss")`` etc. works without
        ``train_cd.py`` (or anything else) knowing ``PairedVideoAdapter``
        sits in between. Everything else behaves exactly like a normal
        ``nn.Module`` (this only fires when the standard attribute lookup —
        including ``nn.Module``'s param/buffer/submodule machinery —
        already failed).
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in _OPTIONAL_RECIPE_HOOKS:
                inner = super().__getattr__("paired_model")
                if hasattr(inner, name):
                    return getattr(inner, name)
            raise

    # -- internals --------------------------------------------------------
    def _predict_pairs_chunked(
        self, frames_a: torch.Tensor, frames_b: torch.Tensor
    ) -> torch.Tensor:
        """frames_a, frames_b: (P, 3, H, W). Returns (P, H, W) logits, run
        through ``predict_pair`` in chunks of ``self.chunk_size``."""
        P = frames_a.shape[0]
        if P == 0:
            H, W = frames_a.shape[-2:]
            return frames_a.new_zeros((0, H, W))
        outs = []
        for start in range(0, P, self.chunk_size):
            end = min(start + self.chunk_size, P)
            outs.append(self.paired_model.predict_pair(frames_a[start:end], frames_b[start:end]))
        return torch.cat(outs, dim=0)

    def forward(
        self,
        images: torch.Tensor,
        num_session_a: Optional[int] = None,
        match_index: Optional[torch.Tensor] = None,
        **_ignored,
    ) -> dict:
        """
        Args:
            images: (B, N, 3, H, W).
            num_session_a: Session-A frame count (identity pairing).
            match_index: Optional per-slot pairing, (N,) or (B, N).
            **_ignored: Absorbs kwargs meant for other model types.

        Returns:
            ``change_logits`` and ``change_prob`` (B, N, H, W); ``change_logits_seq`` if K > 1.
        """
        B, N, C, H, W = images.shape
        change_logits = images.new_zeros((B, N, H, W))
        seq_logits = None  # lazily (B, N, K, H, W) on the first rank-4 result

        def _store(sl: slice, flat_out: torch.Tensor) -> None:
            """Scatter one ``predict_pair`` result into ``change_logits``
            (and ``seq_logits`` when it carries a K axis). ``sl`` selects the
            target slots along N; ``flat_out`` is ``(B*n, H, W)`` or
            ``(B*n, K, H, W)`` with ``n`` = number of slots in ``sl``."""
            nonlocal seq_logits
            n = len(range(*sl.indices(N)))
            if flat_out.dim() == 4:
                K = flat_out.shape[1]
                if seq_logits is None:
                    seq_logits = images.new_zeros((B, N, K, H, W))
                seq_logits[:, sl] = flat_out.reshape(B, n, K, H, W)
                change_logits[:, sl] = flat_out[:, -1].reshape(B, n, H, W)
            else:
                change_logits[:, sl] = flat_out.reshape(B, n, H, W)

        if match_index is not None:
            if match_index.dim() == 1:
                match_index = match_index.unsqueeze(0).expand(B, -1)
            assert match_index.shape == (B, N), (
                f"match_index must be shape (N,) or (B,N)={(B, N)}, "
                f"got {tuple(match_index.shape)}"
            )
            # Flatten every (b, i) slot in the batch into one P-sized call so
            # chunking bounds memory uniformly regardless of B.
            flat_index = match_index.reshape(-1)  # (B*N,)
            images_flat = images.reshape(B * N, C, H, W)
            other_frames = images_flat[
                (torch.arange(B, device=images.device).repeat_interleave(N) * N + flat_index)
            ]
            self_frames = images_flat
            logits_flat = self._predict_pairs_chunked(other_frames, self_frames)
            _store(slice(0, N), logits_flat)
        else:
            if num_session_a is None:
                raise ValueError(
                    "PairedVideoAdapter.forward requires either `match_index` or "
                    "`num_session_a` (identity-pairing mode)."
                )
            M = int(num_session_a)
            assert N == 2 * M, (
                f"Identity pairing requires N == 2*num_session_a (got N={N}, "
                f"num_session_a={M}). Pass an explicit `match_index` for "
                f"unequal or non-adjacent session pairings."
            )
            ref = images[:, :M]  # (B, M, 3, H, W)
            qry = images[:, M:]  # (B, M, 3, H, W)
            ref_flat = ref.reshape(B * M, C, H, W)
            qry_flat = qry.reshape(B * M, C, H, W)

            if self.directions in ("both", "t1_only"):
                # Query (t1) slots: predict_pair(ref, qry) -> aligned to qry.
                _store(slice(M, N), self._predict_pairs_chunked(ref_flat, qry_flat))
            # "t0_only": query slots (already zero-initialized) stay at
            # logit 0 (prob 0.5, neutral).

            if self.directions in ("both", "t0_only"):
                # Reference (t0) slots: predict_pair(qry, ref) -> aligned to ref.
                _store(slice(0, M), self._predict_pairs_chunked(qry_flat, ref_flat))
            # "t1_only": ref slots (already zero-initialized) stay at
            # logit 0 (prob 0.5, neutral) -- fine for datasets whose ref
            # session carries no valid mask.

        out = {
            "change_logits": change_logits,
            "change_prob": torch.sigmoid(change_logits),
        }
        if seq_logits is not None:
            out["change_logits_seq"] = seq_logits
        return out
