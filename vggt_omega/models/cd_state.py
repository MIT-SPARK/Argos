"""Checkpoint format for change-detection models built on a frozen pretrained backbone.

A CD checkpoint stores only the weights trained on top of the backbone: every state_dict
entry outside the model's ``PRETRAINED_MODULES``. The backbone comes from its own release.
"""

import torch.nn as nn


def _pretrained_prefixes(model: nn.Module) -> tuple[str, ...]:
    return tuple(f"{name}." for name in model.PRETRAINED_MODULES)


def trained_state_dict(model: nn.Module, include_pretrained: bool = False) -> dict:
    """State dict without the pretrained backbone (unless ``include_pretrained``, for full fine-tunes)."""
    state = model.state_dict()
    if include_pretrained:
        return state
    prefixes = _pretrained_prefixes(model)
    return {k: v for k, v in state.items() if not k.startswith(prefixes)}


def pretrained_modules_trainable(model: nn.Module) -> bool:
    """True if any backbone parameter requires grad (``unfreeze_all``)."""
    prefixes = _pretrained_prefixes(model)
    return any(p.requires_grad for n, p in model.named_parameters() if n.startswith(prefixes))


def load_trained_state_dict(model: nn.Module, state: dict) -> None:
    """Load a CD checkpoint onto a model whose backbone is already loaded.

    ``state`` must cover every non-backbone key and may also carry backbone keys (full
    fine-tune). Any missing CD key or key unknown to the model raises.
    """
    model_keys = set(model.state_dict())
    prefixes = _pretrained_prefixes(model)
    required = {k for k in model_keys if not k.startswith(prefixes)}
    missing = sorted(required - state.keys())
    unexpected = sorted(state.keys() - model_keys)
    if missing or unexpected:
        raise ValueError(
            f"{type(model).__name__} checkpoint does not match the model config: "
            f"missing {missing[:5]} ({len(missing)} total), "
            f"unexpected {unexpected[:5]} ({len(unexpected)} total)."
        )
    model.load_state_dict(state, strict=False)
