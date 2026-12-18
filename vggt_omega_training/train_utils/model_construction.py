"""Registry-based model construction from a ``model:`` config block.

Owns ``build_model``, ``MODEL_REGISTRY``, and one builder per registered model
name (``argos``, ``sam_cd``, ``rscd``, ``c3po``, ``vscd``).
"""

from __future__ import annotations

import functools
import logging
import os

import torch

from vggt_omega.models.argos import Argos

logger = logging.getLogger(__name__)

# Trainable-baseline checkpoints: ``pretrained_checkpoint`` is an upstream release or one of our
# runs (keys prefixed "paired_model."), detected from its keys. ``baseline_checkpoint`` is always
# native and loads first, so an upstream warm-start can be combined with one of our fine-tunes.


def _read_state_dict(path: str) -> dict:
    """Load a checkpoint file and return a bare state_dict, unwrapping the
    ``{"model": ...}`` / ``{"state_dict": ...}`` training-checkpoint wrapper
    if present (same unwrap rule as ``train_utils.general.load_checkpoint``).
    """
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        return raw["model"]
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        return raw["state_dict"]
    return raw


def _sniff_checkpoint(path: str, prefix: str = "paired_model.") -> tuple:
    """Read *path* once and classify it as ``"pipeline"`` (one of our own
    training-pipeline checkpoints -- a top-level wrapper state_dict, keys
    prefixed by *prefix*, default ``"paired_model."`` for
    ``PairedVideoAdapter``; pass ``"vscd."`` for ``VSCDVideoModel``) or
    ``"native"`` (an upstream/legacy checkpoint, in the baseline's own
    format). Returns ``(kind, state_dict)`` so a pipeline-shaped result
    doesn't need a second read to actually load it.
    """
    state = _read_state_dict(path)
    kind = "pipeline" if any(k.startswith(prefix) for k in state.keys()) else "native"
    return kind, state


def _apply_pipeline_state(
    model: torch.nn.Module, state: dict, path: str, label: str, hint: str = None
) -> None:
    """Load an already-sniffed pipeline state_dict onto *model*, raising a
    clear ``ValueError`` (instead of a bare strict-load ``RuntimeError``) if
    the architecture doesn't match. *hint* lets a caller name its own
    architecture knobs in the error message; defaults to the
    RSCD/C-3PO-oriented wording (their `model:` blocks are the only callers
    that don't pass one).
    """
    if hint is None:
        hint = (
            "the model's architecture knobs (resolution/num_blocks for RSCD, "
            "model_name/mtf/msf for C-3PO, ...)"
        )
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise ValueError(
            f"Failed to load pipeline checkpoint {path!r} for {label}: {e}\n"
            f"This usually means {hint} don't match the source run's "
            f"train_config.yaml."
        ) from e
    logger.info(f"{label}: loaded pipeline checkpoint from {path}")


def _resolve_trainable_baseline_checkpoints(
    model_cfg: dict, label: str, prefix: str = "paired_model."
) -> tuple:
    """Resolve ``baseline_checkpoint``/``pretrained_checkpoint`` for a trainable baseline.

    Returns:
        ``(native_checkpoint, pipeline_state, pipeline_path)``: a path for the model's native
        loader (or None), and a state_dict (with its path) to load onto the built wrapper.
        Two conflicting native paths raise.
    """
    baseline_checkpoint = model_cfg.get("baseline_checkpoint")
    pretrained_checkpoint = model_cfg.get("pretrained_checkpoint")

    native_checkpoint = baseline_checkpoint
    pipeline_state, pipeline_path = None, None

    if pretrained_checkpoint:
        kind, state = _sniff_checkpoint(pretrained_checkpoint, prefix=prefix)
        logger.info(
            f"{label}: model.pretrained_checkpoint={pretrained_checkpoint!r} "
            f"auto-detected as {kind}-format."
        )
        if kind == "pipeline":
            pipeline_state, pipeline_path = state, pretrained_checkpoint
        else:
            if baseline_checkpoint and baseline_checkpoint != pretrained_checkpoint:
                raise ValueError(
                    f"{label}: model.pretrained_checkpoint={pretrained_checkpoint!r} "
                    f"was auto-detected as a native/upstream checkpoint, but "
                    f"model.baseline_checkpoint={baseline_checkpoint!r} is also "
                    f"set to a different path. Set only one, or point both at "
                    f"the same file."
                )
            native_checkpoint = pretrained_checkpoint

    return native_checkpoint, pipeline_state, pipeline_path


def _load_vscd_checkpoint_onto_system(
    vscd_system: torch.nn.Module, path: str, label: str = "VSCD"
) -> None:
    """Load a native (unprefixed) or ``vscd_trainable`` ("vscd."-prefixed) checkpoint onto a
    ``VSCDSystem``; raises on no key overlap and explains shape mismatches."""
    state = _read_state_dict(path)
    if any(k.startswith("vscd.") for k in state.keys()):
        state = {
            (k[len("vscd.") :] if k.startswith("vscd.") else k): v
            for k, v in state.items()
        }
    own_keys = set(vscd_system.state_dict().keys())
    if not (own_keys & set(state.keys())):
        raise ValueError(
            f"{label}: checkpoint {path!r} has zero overlapping keys with "
            f"the constructed VSCDSystem -- almost certainly the wrong "
            f"file or format, not a benign partial mismatch."
        )
    try:
        missing, unexpected = vscd_system.load_state_dict(state, strict=False)
    except RuntimeError as e:
        raise ValueError(
            f"{label}: failed to load checkpoint {path!r} onto VSCDSystem: "
            f"{e}\nThis usually means an architecture knob doesn't match "
            f"the source run -- especially img_size (SAM's pos_embed is "
            f"bicubic-resized to img_size // 16 at construction time, so a "
            f"resolution mismatch is a genuine shape conflict, not a "
            f"skippable key), or use_at/use_cf/use_csp/topk_ref_per_t/"
            f"max_msp_len."
        ) from e
    logger.info(
        f"{label}: loaded checkpoint from {path} "
        f"({len(state) - len(unexpected)} matched, {len(missing)} missing, "
        f"{len(unexpected)} unexpected)."
    )


def _warn_unknown_checkpoint_keys(model_cfg: dict, known: set, label: str) -> None:
    """Unknown ``model:`` keys are silently ignored by the dict-based
    builders below -- that silence previously hid a config setting
    ``baseline_checkpoint`` on a builder that only read
    ``pretrained_checkpoint`` (or vice versa), evaluating a fully random
    head with no error at all. Warn loudly instead whenever a
    ``*_checkpoint``-shaped key shows up that this builder doesn't read.
    """
    unknown = {
        k for k in model_cfg if k.endswith("checkpoint") and k not in known
    }
    if unknown:
        logger.warning(
            f"{label}: model config has unrecognized checkpoint key(s) "
            f"{sorted(unknown)} -- they will be silently ignored. Expected "
            f"one of {sorted(known)}."
        )


# ===========================================================================
# Model construction — registry-based dispatcher
# ===========================================================================


def _build_argos(model_cfg: dict, device: torch.device, **_) -> Argos:
    """Build Argos from a ``model:`` config block.

    Args (config keys):
        checkpoint: Base VGGT-Omega weights (required).
        pretrained_checkpoint: Trained CD weights loaded on top (see ``cd_state.py``).
        unfreeze_all: Fine-tune the whole model (default False).
        cd_intermediate_layer_idx, cd_out_channels, cd_resize_scales: Change-head layers and widths.
        cd_warm_start: Copy compatible depth-head weights into the change head (default True).
        enable_inter_session_attn, inter_session_attn_block_type, inter_session_attn_num_heads:
            Cross-session attention ("full" or "bare" blocks).
        camera_reader_type, camera_reader_hidden_ratio, camera_reader_use_residual:
            CameraReader ("mlp", "film" or null); forces ``enable_camera``.
    """
    from vggt_omega_training.train_utils.general import load_checkpoint as _load_ckpt

    cd_intermediate_layer_idx = model_cfg.get("cd_intermediate_layer_idx", [4, 11, 17, 23])
    cd_out_channels = model_cfg.get("cd_out_channels", [256, 512, 1024, 1024])
    cd_resize_scales = model_cfg.get("cd_resize_scales", None)
    warm_start = bool(model_cfg.get("cd_warm_start", True))
    enable_inter_session_attn = bool(model_cfg.get("enable_inter_session_attn", False))
    inter_session_attn_block_type = model_cfg.get("inter_session_attn_block_type", "full")
    inter_session_attn_num_heads = model_cfg.get("inter_session_attn_num_heads", 16)
    camera_reader_type = model_cfg.get("camera_reader_type", None)
    camera_reader_hidden_ratio = model_cfg.get("camera_reader_hidden_ratio", 0.5)
    camera_reader_use_residual = bool(model_cfg.get("camera_reader_use_residual", True))

    enable_camera = model_cfg.get("enable_camera", False)
    if camera_reader_type and not enable_camera:
        logger.info("camera_reader_type set — forcing enable_camera=True (CameraReader needs it).")
        enable_camera = True

    model = Argos(
        enable_camera=enable_camera,
        enable_depth=model_cfg.get("enable_depth", True),
        enable_alignment=model_cfg.get("enable_alignment", False),
        enable_change=model_cfg.get("enable_change", True),
        cd_intermediate_layer_idx=cd_intermediate_layer_idx,
        cd_out_channels=cd_out_channels,
        cd_resize_scales=cd_resize_scales,
        enable_inter_session_attn=enable_inter_session_attn,
        inter_session_attn_block_type=inter_session_attn_block_type,
        inter_session_attn_num_heads=inter_session_attn_num_heads,
        camera_reader_type=camera_reader_type,
        camera_reader_hidden_ratio=camera_reader_hidden_ratio,
        camera_reader_use_residual=camera_reader_use_residual,
    ).to(device)

    ckpt_path = model_cfg.get("checkpoint", "vggt_omega_1b_512.pt")
    logger.info(f"Loading base checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    backbone_prefixes = tuple(f"{m}." for m in Argos.PRETRAINED_MODULES)
    missing_backbone = [k for k in missing if k.startswith(backbone_prefixes)]
    if missing_backbone:
        raise ValueError(f"Base checkpoint {ckpt_path} lacks backbone keys: {missing_backbone[:5]}")
    if unexpected:
        logger.info(f"Base checkpoint keys unused by this config: {len(unexpected)}")
    logger.info("Base backbone loaded; CD modules come from warm start / pretrained_checkpoint.")

    if warm_start:
        model.warm_start_change_head_from_depth()
    else:
        logger.info("warm_start=false — CD head keeps its random initialization (no depth-head copy).")

    unfreeze_all = bool(model_cfg.get("unfreeze_all", False))
    if unfreeze_all:
        logger.info("Fine-tuning entire model (unfreeze_all=true).")
        for p in model.parameters():
            p.requires_grad = True
        model.train()
    else:
        model.freeze_for_cd_training()

    pretrained_checkpoint = model_cfg.get("pretrained_checkpoint") or ""
    if pretrained_checkpoint:
        logger.info(f"Loading pretrained CD checkpoint: {pretrained_checkpoint}")
        _load_ckpt(pretrained_checkpoint, model, optimizer=None, strict=False)
        logger.info("Pretrained CD checkpoint loaded.")
    else:
        logger.info(
            "No pretrained_checkpoint set — CD head keeps its warm-started "
            "(untrained) weights."
        )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_trainable:,}")
    return model


def _build_sam_cd(model_cfg: dict, device: torch.device, **_) -> "SAMCD":
    """Build SAMCD (SAM-backbone ablation) from a ``model:`` config block.

    Args (config keys):
        sam_variant: "vit_b" (default), "vit_l" or "vit_h".
        sam_checkpoint: SAM weights (default: $SAM_CKPT_VIT_* or the third_party path).
        freeze_sam, sam_chunk_size, unfreeze_all: Freezing and forward chunking.
        cd_intermediate_layer_idx: Default: the variant's global-attention blocks.
        cd_out_channels, cd_resize_scales: As for Argos.
        enable_inter_session_attn: Default True (SAM has no cross-frame attention).
        inter_session_attn_block_type, inter_session_attn_num_heads (default 12): As for Argos.
        camera_reader_*: As for Argos, fed a pooled frame token.

    There is no ``cd_warm_start``: SAM has no depth head.
    """
    from vggt_omega.models.sam_cd import SAMCD  # needs segment_anything

    from vggt_omega_training.train_utils.general import load_checkpoint as _load_ckpt

    known_checkpoint_keys = {"sam_checkpoint", "pretrained_checkpoint"}
    _warn_unknown_checkpoint_keys(model_cfg, known_checkpoint_keys, "sam_cd")

    model = SAMCD(
        sam_variant=model_cfg.get("sam_variant", "vit_b"),
        sam_checkpoint=model_cfg.get("sam_checkpoint"),
        freeze_sam=bool(model_cfg.get("freeze_sam", True)),
        sam_chunk_size=model_cfg.get("sam_chunk_size"),
        cd_intermediate_layer_idx=model_cfg.get("cd_intermediate_layer_idx"),
        cd_out_channels=model_cfg.get("cd_out_channels", [256, 512, 1024, 1024]),
        cd_resize_scales=model_cfg.get("cd_resize_scales"),
        enable_inter_session_attn=bool(model_cfg.get("enable_inter_session_attn", True)),
        inter_session_attn_block_type=model_cfg.get("inter_session_attn_block_type", "full"),
        inter_session_attn_num_heads=model_cfg.get("inter_session_attn_num_heads", 12),
        camera_reader_type=model_cfg.get("camera_reader_type"),
        camera_reader_hidden_ratio=model_cfg.get("camera_reader_hidden_ratio", 0.5),
        camera_reader_use_residual=bool(model_cfg.get("camera_reader_use_residual", True)),
    ).to(device)

    unfreeze_all = bool(model_cfg.get("unfreeze_all", False))
    if unfreeze_all:
        logger.info("Fine-tuning entire model (unfreeze_all=true), including SAM backbone.")
        for p in model.parameters():
            p.requires_grad = True
        model.train()
    else:
        model.freeze_for_cd_training()

    pretrained_checkpoint = model_cfg.get("pretrained_checkpoint") or ""
    if pretrained_checkpoint:
        logger.info(f"Loading pretrained CD checkpoint: {pretrained_checkpoint}")
        _load_ckpt(pretrained_checkpoint, model, optimizer=None, strict=False)
        logger.info("Pretrained CD checkpoint loaded.")
    else:
        logger.info(
            "No pretrained_checkpoint set — change_head/inter_session_attn/camera_reader "
            "keep their random initialization (SAMCD has no warm-start path)."
        )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_trainable:,}")
    return model


def _build_backbone_cd(model_cfg: dict, device: torch.device, *, backbone: str, **_):
    """Build a DINOv2 / Pi3 backbone-swap model (``dinov2_cd``, ``pi3_cd``); the CD head trains from scratch.

    Config keys: ``backbone_checkpoint``, ``dinov2_variant``, ``pretrained_checkpoint``, plus the
    ``cd_*``/``camera_reader_*`` keys of ``sam_cd``.
    Needs ``scripts/install_baselines.sh --with-backbones``.
    """
    from vggt_omega.models.backbone_cd import BACKBONE_CD_CLASSES
    from vggt_omega_training.train_utils.general import load_checkpoint as _load_ckpt

    _warn_unknown_checkpoint_keys(
        model_cfg, {"backbone_checkpoint", "pretrained_checkpoint"}, f"{backbone}_cd"
    )
    if model_cfg.get("unfreeze_all"):
        raise ValueError(f"{backbone}_cd does not support unfreeze_all (frozen-backbone ablation).")

    kwargs = dict(
        checkpoint=model_cfg.get("backbone_checkpoint"),
        cd_intermediate_layer_idx=model_cfg.get("cd_intermediate_layer_idx"),
        cd_out_channels=model_cfg.get("cd_out_channels", [256, 512, 1024, 1024]),
        cd_resize_scales=model_cfg.get("cd_resize_scales"),
        enable_inter_session_attn=bool(model_cfg.get("enable_inter_session_attn", True)),
        inter_session_attn_block_type=model_cfg.get("inter_session_attn_block_type", "full"),
        inter_session_attn_num_heads=model_cfg.get("inter_session_attn_num_heads", 16),
        camera_reader_type=model_cfg.get("camera_reader_type"),
        camera_reader_hidden_ratio=model_cfg.get("camera_reader_hidden_ratio", 0.5),
        camera_reader_use_residual=bool(model_cfg.get("camera_reader_use_residual", True)),
    )
    if backbone == "dinov2":
        kwargs["variant"] = model_cfg.get("dinov2_variant", "vitl14_reg")
    model = BACKBONE_CD_CLASSES[backbone](**kwargs)

    model = model.to(device)
    model.freeze_for_cd_training()

    pretrained_checkpoint = model_cfg.get("pretrained_checkpoint") or ""
    if pretrained_checkpoint:
        logger.info(f"Loading pretrained CD checkpoint: {pretrained_checkpoint}")
        _load_ckpt(pretrained_checkpoint, model, optimizer=None, strict=False)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_trainable:,}")
    return model


def _build_rscd(model_cfg: dict, device: torch.device, **_):
    """Load an RSCD baseline model from a ``model:`` config block.

    Expected keys in *model_cfg*:
    - ``baseline_checkpoint`` — path to the RSCD .pth checkpoint
    - ``baseline_dataset``    — ``"VL-CMU-CD"`` or ``"PSCD"``
    """
    from vggt_omega_training.baseline_utils.rscd_adapter import load_rscd_release

    ckpt_path = model_cfg["baseline_checkpoint"]
    dataset = model_cfg.get("baseline_dataset", "VL-CMU-CD")
    logger.info(f"Loading RSCD baseline checkpoint: {ckpt_path}  (dataset={dataset})")
    model = load_rscd_release(ckpt_path, dataset=dataset, device=device)
    model.to(device).eval()
    logger.info("RSCD baseline loaded.")
    return model


def _build_c3po(model_cfg: dict, device: torch.device, **_):
    """Load an eval-only C-3PO model.

    Config keys: ``baseline_checkpoint``, ``model_type``, ``mtf``, ``msf``, ``num_classes``
    (default 2), ``t0_target`` (default True).
    """
    from c3po.model import get_C3PO_model_for_vggt

    # C-3PO checkpoints store a pickled Namespace inside 'args'; weights_only=True fails.
    _real_torch_load = torch.load

    def _torch_load_no_weights_only(*args, **kwargs):
        kwargs["weights_only"] = False
        return _real_torch_load(*args, **kwargs)

    torch.load = _torch_load_no_weights_only
    try:
        ckpt_path = model_cfg["baseline_checkpoint"]
        model_name = model_cfg["model_type"]
        mtf = model_cfg["mtf"]
        msf = int(model_cfg["msf"])
        num_classes = int(model_cfg.get("num_classes", 2))
        t0_target = bool(model_cfg.get("t0_target", True))
        logger.info(
            f"Loading C-3PO baseline: {ckpt_path}  "
            f"(model={model_name}, mtf={mtf}, msf={msf})"
        )
        model = get_C3PO_model_for_vggt(
            ckpt=ckpt_path,
            model_name=model_name,
            mtf=mtf,
            msf=msf,
            num_classes=num_classes,
            t0_target=t0_target,
            device=str(device),
        )
    finally:
        torch.load = _real_torch_load  # always restore

    model.to(device).eval()
    logger.info("C-3PO baseline loaded.")
    return model


def _build_rscd_trainable(model_cfg: dict, device: torch.device, **_):
    """Build a trainable RSCD model (``RSCDPairedModel`` in ``PairedVideoAdapter``).

    Args (config keys, all optional):
        resolution: Multiple of 14 (default 252).
        num_blocks, layer1, facet1, facet2, num_heads, dropout_rate, dino_model: Architecture.
        pretrained_checkpoint: Upstream release or one of our runs (format auto-detected).
        baseline_checkpoint: Upstream warm-start applied before ``pretrained_checkpoint``.
        chunk_size: Pairs per forward pass (default 8).
        directions: "both" (default), "t0_only" or "t1_only".
        class_weight: CE weights [no_change, change]; set per dataset (RSCD uses the other
            class's frequency), since unweighted CE collapses on rare-change data.

    Optimizer settings (lr, weight_decay, warmup_frac) come from the top-level config.
    """
    from vggt_omega_training.baseline_utils.adapter import PairedVideoAdapter
    from vggt_omega_training.baseline_utils.rscd_adapter import RSCDPairedModel

    _warn_unknown_checkpoint_keys(
        model_cfg, {"baseline_checkpoint", "pretrained_checkpoint"}, "RSCD"
    )

    class_weight = model_cfg.get("class_weight")
    if class_weight is not None:
        class_weight = torch.tensor(class_weight, dtype=torch.float32)
        if class_weight.shape != (2,):
            raise ValueError(
                f"model.class_weight must be a 2-element [no_change, change] "
                f"list, got shape {list(class_weight.shape)}"
            )

    native_checkpoint, pipeline_state, pipeline_path = (
        _resolve_trainable_baseline_checkpoints(model_cfg, "RSCD")
    )

    paired_model = RSCDPairedModel(
        resolution=int(model_cfg.get("resolution", 252)),
        num_blocks=int(model_cfg.get("num_blocks", 1)),
        layer1=int(model_cfg.get("layer1", 11)),
        facet1=model_cfg.get("facet1", "query"),
        facet2=model_cfg.get("facet2", "query"),
        num_heads=int(model_cfg.get("num_heads", 1)),
        dropout_rate=float(model_cfg.get("dropout_rate", 0.1)),
        dino_model=model_cfg.get("dino_model", "dinov2_vits14"),
        baseline_checkpoint=native_checkpoint,
        class_weight=class_weight,
    ).to(device)

    model = PairedVideoAdapter(
        paired_model,
        chunk_size=int(model_cfg.get("chunk_size", 8)),
        directions=model_cfg.get("directions", "both"),
    ).to(device)

    if pipeline_state is not None:
        _apply_pipeline_state(model, pipeline_state, pipeline_path, "RSCD")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"RSCD (trainable) loaded: resolution={paired_model.resolution}, "
        f"native_checkpoint={native_checkpoint}, "
        f"pipeline_checkpoint={pipeline_path}, "
        f"class_weight={class_weight.tolist() if class_weight is not None else None}, "
        f"trainable parameters: {n_trainable:,}"
    )
    return model


def _build_c3po_trainable(model_cfg: dict, device: torch.device, **_):
    """Build a trainable C-3PO-family model (``C3POPairedModel`` in ``PairedVideoAdapter``).

    Args (config keys, all optional):
        model_name, mtf, msf, num_classes: Architecture (default resnet18_mtf_msf_deeplabv3,
            iade, 4, 2); also covers fc_ef, fc_siam_*, dr_tanet and cscdnet.
        pretrained_checkpoint: Upstream release or one of our runs (format auto-detected).
        baseline_checkpoint: Upstream warm-start applied before ``pretrained_checkpoint``.
        chunk_size: Pairs per forward pass (default 8).
        directions: "both" (default), "t0_only" or "t1_only".
        class_weight: CE weights [no_change, change], set per dataset.
        freeze_batchnorm: Freeze BatchNorm in train() (default True); set false for the
            from-scratch U-Nets (fc_ef, fc_siam_*).

    Optimizer settings come from the top-level config.
    """
    from vggt_omega_training.baseline_utils.adapter import PairedVideoAdapter
    from vggt_omega_training.baseline_utils.c3po_adapter import C3POPairedModel

    _warn_unknown_checkpoint_keys(
        model_cfg, {"baseline_checkpoint", "pretrained_checkpoint"}, "C-3PO"
    )

    class_weight = model_cfg.get("class_weight")
    if class_weight is not None:
        class_weight = torch.tensor(class_weight, dtype=torch.float32)
        if class_weight.shape != (2,):
            raise ValueError(
                f"model.class_weight must be a 2-element [no_change, change] "
                f"list, got shape {list(class_weight.shape)}"
            )

    native_checkpoint, pipeline_state, pipeline_path = (
        _resolve_trainable_baseline_checkpoints(model_cfg, "C-3PO")
    )

    paired_model = C3POPairedModel(
        model_name=model_cfg.get("model_name", "resnet18_mtf_msf_deeplabv3"),
        mtf=model_cfg.get("mtf", "iade"),
        msf=int(model_cfg.get("msf", 4)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        baseline_checkpoint=native_checkpoint,
        class_weight=class_weight,
        freeze_batchnorm=bool(model_cfg.get("freeze_batchnorm", True)),
        query_slot=model_cfg.get("query_slot", "last"),
    ).to(device)

    model = PairedVideoAdapter(
        paired_model,
        chunk_size=int(model_cfg.get("chunk_size", 8)),
        directions=model_cfg.get("directions", "both"),
    ).to(device)

    if pipeline_state is not None:
        _apply_pipeline_state(model, pipeline_state, pipeline_path, "C-3PO")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"C-3PO (trainable) loaded: model_name={paired_model.model_name}, "
        f"native_checkpoint={native_checkpoint}, "
        f"pipeline_checkpoint={pipeline_path}, "
        f"class_weight={class_weight.tolist() if class_weight is not None else None}, "
        f"trainable parameters: {n_trainable:,}"
    )
    return model


def _build_terdnet_trainable(model_cfg: dict, device: torch.device, **_):
    """Build a trainable TERDNet model (``TERDNetPairedModel`` in ``PairedVideoAdapter``), also used for eval.

    Args (config keys, all optional):
        fusion_type: "ours" (default), "feature", "local_corr" or "global_corr".
        pyramid_levels: Must be 4.
        decoder_iters: Recurrent decoder iterations, all deep-supervised (default 5).
        num_classes: Output channels (default 2).
        sam_checkpoint: SAM ViT-B weights, needed to build the model.
        query_slot: Which input holds the predicted frame, "last" (default) or "first";
            checkpoint-specific (terdnet_pscd.pth needs "first").
        deep_supervision: Supervise every decoder iteration (default True).
        pretrained_checkpoint: Upstream release or one of our runs (format auto-detected).
        baseline_checkpoint: Upstream warm-start applied before ``pretrained_checkpoint``.
        chunk_size: Pairs per forward pass (default 4).
        directions: "both" (default), "t0_only" or "t1_only".
        class_weight: CE weights [no_change, change].

    Optimizer settings come from the top-level config.
    """
    from vggt_omega_training.baseline_utils.adapter import PairedVideoAdapter
    from vggt_omega_training.baseline_utils.terdnet_adapter import TERDNetPairedModel

    # sam_checkpoint ends in "checkpoint" -- must be in `known` or every run
    # logs a spurious _warn_unknown_checkpoint_keys warning.
    _warn_unknown_checkpoint_keys(
        model_cfg,
        {"baseline_checkpoint", "pretrained_checkpoint", "sam_checkpoint"},
        "TERDNet",
    )

    class_weight = model_cfg.get("class_weight")
    if class_weight is not None:
        class_weight = torch.tensor(class_weight, dtype=torch.float32)
        if class_weight.shape != (2,):
            raise ValueError(
                f"model.class_weight must be a 2-element [no_change, change] "
                f"list, got shape {list(class_weight.shape)}"
            )

    native_checkpoint, pipeline_state, pipeline_path = (
        _resolve_trainable_baseline_checkpoints(model_cfg, "TERDNet")
    )

    paired_model = TERDNetPairedModel(
        fusion_type=model_cfg.get("fusion_type", "ours"),
        pyramid_levels=int(model_cfg.get("pyramid_levels", 4)),
        decoder_iters=int(model_cfg.get("decoder_iters", 5)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        sam_checkpoint=model_cfg.get("sam_checkpoint"),
        query_slot=model_cfg.get("query_slot", "last"),
        deep_supervision=bool(model_cfg.get("deep_supervision", True)),
        baseline_checkpoint=native_checkpoint,
        class_weight=class_weight,
    ).to(device)

    model = PairedVideoAdapter(
        paired_model,
        chunk_size=int(model_cfg.get("chunk_size", 4)),
        directions=model_cfg.get("directions", "both"),
    ).to(device)

    if pipeline_state is not None:
        _apply_pipeline_state(model, pipeline_state, pipeline_path, "TERDNet")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"TERDNet (trainable) loaded: fusion_type={model_cfg.get('fusion_type', 'ours')}, "
        f"decoder_iters={paired_model.decoder_iters}, "
        f"query_slot={paired_model.query_slot}, "
        f"deep_supervision={paired_model.deep_supervision}, "
        f"native_checkpoint={native_checkpoint}, "
        f"pipeline_checkpoint={pipeline_path}, "
        f"class_weight={class_weight.tolist() if class_weight is not None else None}, "
        f"trainable parameters: {n_trainable:,}"
    )
    return model


def _build_vscd_trainable(model_cfg: dict, device: torch.device, image_resolution: int = None, **_):
    """Build a trainable VSCD model (``VSCDSystem`` in ``VSCDVideoModel``).

    Args (config keys):
        sam_root, sam_ckpt: segment-anything checkout and SAM ViT-B weights (required).
        img_size: Square SAM input size, multiple of 16 (default: image_resolution).
        num_frames_fixed: Frames per session (default 8).
        backbone_chunk, use_at, use_cf, use_csp, ...: Forwarded to ``make_vscd_cfg``.
        train_both_directions, two_way_eval: Predict both sessions (default False).
        bce_weight, dice_weight: Loss weights (default 1.0).
        lr_schedule: "constant" (default) or "cosine".
        pretrained_checkpoint: Upstream release or one of our runs (format auto-detected).
        baseline_checkpoint: Upstream warm-start applied before ``pretrained_checkpoint``.

    Optimizer settings come from the top-level config.
    """
    import vscd.vscd_pipeline_adapter as adapter

    from vggt_omega_training.baseline_utils.vscd_adapter import VSCDVideoModel

    _warn_unknown_checkpoint_keys(
        model_cfg, {"baseline_checkpoint", "pretrained_checkpoint"}, "VSCD"
    )

    img_size = int(model_cfg.get("img_size", image_resolution or 1024))
    num_frames_fixed = int(model_cfg.get("num_frames_fixed", 8))
    train_both_directions = bool(model_cfg.get("train_both_directions", False))
    two_way_eval = bool(model_cfg.get("two_way_eval", False))
    bce_weight = float(model_cfg.get("bce_weight", 1.0))
    dice_weight = float(model_cfg.get("dice_weight", 1.0))
    lr_schedule = model_cfg.get("lr_schedule", "constant")

    _consumed = {
        "name", "img_size", "num_frames_fixed", "train_both_directions",
        "two_way_eval", "bce_weight", "dice_weight", "lr_schedule",
        "baseline_checkpoint", "pretrained_checkpoint",
    }
    vscd_kwargs = {k: v for k, v in model_cfg.items() if k not in _consumed}
    # make_vscd_cfg recomputes use_* from the no_* flags after overrides, so translate
    # use_* keys into no_* overrides or they would be ignored.
    for flag in ("use_at", "use_cf", "use_csp", "use_unfold"):
        if flag in vscd_kwargs:
            vscd_kwargs["no_" + flag[len("use_"):]] = not vscd_kwargs.pop(flag)

    cfg = adapter.make_vscd_cfg(
        img_size=img_size, num_frames_fixed=num_frames_fixed, **vscd_kwargs
    )
    vscd_system = adapter.build_vscd_system(cfg, device=device, ckpt=None)

    model = VSCDVideoModel(
        vscd_system,
        img_size=img_size,
        train_both_directions=train_both_directions,
        two_way_eval=two_way_eval,
        bce_weight=bce_weight,
        dice_weight=dice_weight,
        lr_schedule=lr_schedule,
    ).to(device)

    native_checkpoint, pipeline_state, pipeline_path = (
        _resolve_trainable_baseline_checkpoints(model_cfg, "VSCD", prefix="vscd.")
    )
    if native_checkpoint:
        _load_vscd_checkpoint_onto_system(vscd_system, native_checkpoint, label="VSCD")
    if pipeline_state is not None:
        _apply_pipeline_state(
            model, pipeline_state, pipeline_path, "VSCD",
            hint=(
                "an architecture knob doesn't match the source run -- "
                "especially img_size (SAM's pos_embed is bicubic-resized to "
                "img_size // 16 at construction time, so a resolution "
                "mismatch is a genuine shape conflict), or "
                "use_at/use_cf/use_csp/topk_ref_per_t/max_msp_len"
            ),
        )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"VSCD (trainable) loaded: img_size={img_size}, "
        f"num_frames_fixed={num_frames_fixed}, "
        f"train_both_directions={train_both_directions}, "
        f"two_way_eval={two_way_eval}, native_checkpoint={native_checkpoint}, "
        f"pipeline_checkpoint={pipeline_path}, "
        f"trainable parameters: {n_trainable:,}"
    )
    return model


def _build_scenediff(model_cfg: dict, device: torch.device, **_):
    """Build the training-free SceneDiff baseline (eval only; needs the ``scenediff`` env).

    Args (config keys, all optional):
        repo_root, config_path: SceneDiff checkout and its YAML.
        cache_dir: Where per-scene ``object_masks.pkl`` are written.
        use_sam_cache: Cache SAM masks next to the input frames (default False).
        reuse_predictions: Reuse cached predictions; excluded from runtime stats (default False).
        legacy_cache_fallback: Also check the old flat cache path; only safe for datasets
            without ``window_size`` (default False).
        overrides: Nested dict merged into the SceneDiff YAML.
        seed: Pipeline seed (default 42).
    """
    from vggt_omega_training.baseline_utils.scenediff_adapter import SceneDiffZeroShotModel

    repo_root = model_cfg.get("repo_root", "cd_baselines/scene_diff")
    config_path = model_cfg.get(
        "config_path", os.path.join(repo_root, "configs", "scenediff_config.yml")
    )
    model = SceneDiffZeroShotModel(
        config_path=config_path,
        repo_root=repo_root,
        cache_dir=model_cfg.get("cache_dir", "runs/scenediff_zeroshot_cache"),
        use_sam_cache=bool(model_cfg.get("use_sam_cache", False)),
        reuse_predictions=bool(model_cfg.get("reuse_predictions", False)),
        legacy_cache_fallback=bool(model_cfg.get("legacy_cache_fallback", False)),
        overrides=model_cfg.get("overrides", None),
        device=device,
        seed=int(model_cfg.get("seed", 42)),
    )
    logger.info(
        f"SceneDiff zero-shot baseline loaded (repo_root={repo_root}, "
        f"cache_dir={model.cache_dir}, use_sam_cache={model._config['cache']['use_sam_cache']}, "
        f"reuse_predictions={model.reuse_predictions})."
    )
    return model


# Registry: model name → builder function.
# To add a new model, implement a builder with signature
# ``(model_cfg: dict, device: torch.device, **kwargs)`` and register it here.
MODEL_REGISTRY = {
    "argos": _build_argos,
    "sam_cd": _build_sam_cd,
    # Backbone ablation (needs scripts/install_baselines.sh --with-backbones):
    "dinov2_cd": functools.partial(_build_backbone_cd, backbone="dinov2"),
    "pi3_cd": functools.partial(_build_backbone_cd, backbone="pi3"),
    "rscd": _build_rscd,
    "rscd_trainable": _build_rscd_trainable,
    "c3po": _build_c3po,
    "c3po_trainable": _build_c3po_trainable,
    "terdnet_trainable": _build_terdnet_trainable,
    "vscd_trainable": _build_vscd_trainable,
    "scenediff": _build_scenediff,
}


def build_model(cfg, device: torch.device):
    """Dispatch model construction based on ``cfg.model['name']``.

    *cfg.model* is a dict (from the YAML ``model:`` block) with at least a
    ``name`` key selecting from ``MODEL_REGISTRY``.  All other keys are
    model-specific and forwarded to the corresponding builder.
    """
    model_cfg = cfg.model
    name = model_cfg.get("name")
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model name '{name}'. Available: {sorted(MODEL_REGISTRY.keys())}"
        )
    # image_resolution: only vscd_trainable's builder reads this (as its
    # img_size default when model.img_size is unset); every other builder's
    # signature ends in **_ and ignores it.
    return MODEL_REGISTRY[name](
        model_cfg, device=device, image_resolution=getattr(cfg, "image_resolution", None)
    )