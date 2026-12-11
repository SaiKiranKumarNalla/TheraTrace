"""3D lesion segmentation for TheraTrace-Check: a SegResNet fine-tuned from the MONAI
wholeBody_ct_segmentation bundle (Apache-2.0, low-res, 3 mm) to segment lesions
from a 2-channel CT+PET input.

Units (AGENTS.md rule 8): CT voxels are Hounsfield units, PET voxels are SUVbw
g/mL, ``spacing_mm`` is ``(sx, sy, sz)`` in mm with one entry per numpy axis
``(x, y, z)``, volumes are in mL (1 mL = 1000 mm^3). All model code is PyTorch
(AGENTS.md rule 1); all arrays in tests are small synthetic ones (rule 6).
"""
from __future__ import annotations

import numpy as np  # voxel math on CT HU / PET SUV arrays
import torch  # model definition + checkpoint loading (AGENTS.md rule 1)
from monai.losses import DiceCELoss  # combined Dice + cross-entropy training loss
from monai.networks.nets import SegResNet  # backbone of the wholeBody_ct_segmentation bundle
from monai.transforms import (Compose, EnsureTyped, RandCropByPosNegLabeld, RandFlipd,
                              RandScaleIntensityd, RandShiftIntensityd, SpatialPadd)

from petct.features import label_lesions  # reuse the exact 26-connectivity labelling of features.py
from petct.runlog import get_logger  # AGENTS.md rule 3: log everything, never print

log = get_logger(__name__)

# Key names below were found by instantiating the 1-channel/105-class SegResNet of the
# wholeBody bundle and diffing its 83-key state_dict against the 2-channel/2-class model
# used here (only 3 keys differ in shape) -- inspected, not guessed.
_INPUT_KEY = "convInit.conv.weight"  # first conv: [32,1,3,3,3] in the bundle -> [32,2,3,3,3] here
# 105-class final 1x1x1 conv of the head: dropped on load, stays at MONAI's fresh 2-class init
_HEAD_KEYS = ("conv_final.2.conv.weight", "conv_final.2.conv.bias")


def build_model(pretrained_path: str | None, pet_init_scale: float = 0.5) -> torch.nn.Module:
    """Build the 2-channel (CT+PET) -> 2-class (background/lesion) SegResNet.

    The architecture is exactly the MONAI wholeBody_ct_segmentation low-res SegResNet
    (Apache-2.0, trained at 3 mm), with ``in_channels`` 1->2 and ``out_channels`` 105->2.

    Args:
        pretrained_path: checkpoint of the 1-channel/105-class bundle, either a raw
            state_dict or a dict with a ``"state_dict"`` entry; None = MONAI fresh init.
        pet_init_scale: the PET channel of the first conv is initialised as
            ``pet_init_scale *`` the pretrained CT kernel, so the net starts close to
            CT-only behaviour and learns the PET contribution gradually.
    Returns:
        The SegResNet model on CPU.
    Raises:
        AssertionError: if loading leaves any key missing other than the 105-class head
            (``conv_final.2.*``) or any key unexpected -- a silent backbone mismatch
            must never pass.
        FileNotFoundError: if ``pretrained_path`` does not exist (raised by torch.load).
    """
    # init_filters/blocks_down/blocks_up/dropout_prob match the published low-res bundle config
    model = SegResNet(spatial_dims=3, in_channels=2, out_channels=2, init_filters=32,
                      blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
    if pretrained_path is None:
        log.info("build_model: pretrained_path=None -> MONAI fresh init (2ch in / 2cls out)")
        return model
    ckpt = torch.load(pretrained_path, map_location="cpu")  # bundle weights are CPU-loadable
    # bundles usually wrap the weights; a raw state_dict maps keys to tensors directly
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    new_sd = model.state_dict()  # reference shapes of the 2-channel/2-class model
    adapted: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    for key, value in state.items():
        if key == _INPUT_KEY and value.ndim == 5 and value.shape[1] == 1:
            # channel 0 (CT) = pretrained kernel, channel 1 (PET) = kernel * pet_init_scale;
            # torch.cat along dim=1 turns [32,1,3,3,3] into [32,2,3,3,3]
            adapted[key] = torch.cat([value, value * pet_init_scale], dim=1)
        elif key not in new_sd or new_sd[key].shape != value.shape:
            # shape mismatch (the 105-class conv_final) or unknown key: drop it so the
            # layer keeps MONAI's fresh init; the asserts below allow only head keys here
            dropped.append(key)
        else:
            adapted[key] = value  # shape matches -> reuse the pretrained weight as is
    missing, unexpected = model.load_state_dict(adapted, strict=False)  # strict=False: head stays fresh
    log.info("build_model: loaded %s (%d keys), dropped %s; load_state_dict missing=%s unexpected=%s",
             pretrained_path, len(adapted), dropped, missing, unexpected)
    assert unexpected == [], f"unexpected keys in checkpoint {pretrained_path}: {unexpected}"
    assert set(dropped) <= set(_HEAD_KEYS), \
        f"checkpoint {pretrained_path} does not match the bundle architecture, dropped: {dropped}"
    assert set(missing) <= set(_HEAD_KEYS), \
        f"only the 105-class head {_HEAD_KEYS} may be missing, got missing={missing}"
    return model


def set_stage(model: torch.nn.Module, stage: str) -> int:
    """Set which parameters are trainable for a fine-tuning stage.

    Args:
        model: the SegResNet from ``build_model``.
        stage: "A" = freeze everything except the input conv (``convInit``) and the
            classification head (``conv_final``), so only the 1->2-channel input
            adaptation and the 105->2-class head are learned first; "B" = unfreeze all.
    Returns:
        Number of trainable parameters (also logged).
    Raises:
        ValueError: for any stage other than "A" or "B".
    """
    if stage == "A":
        # prefix match: "convInit.*" is the input conv, "conv_final.*" the head
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("convInit") or name.startswith("conv_final")
    elif stage == "B":
        for param in model.parameters():
            param.requires_grad = True  # full fine-tuning of the whole backbone
    else:
        raise ValueError(f"unknown stage {stage!r}: expected 'A' or 'B'")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log.info("set_stage(%s): %d / %d parameters trainable", stage, n_train, n_all)
    return n_train


def preprocess_arrays(ct_hu: np.ndarray, pet_suv: np.ndarray) -> np.ndarray:
    """Normalise a CT (HU) + PET (SUVbw) pair into a float32 [2,X,Y,Z] network input.

    CT follows the MONAI wholeBody bundle exactly: z-score over non-zero voxels
    (``NormalizeIntensity(nonzero=True)``: background voxels stay 0, stats are the
    mean / population std of the non-zero voxels, std 0 -> divisor 1, no non-zero
    voxel -> identity), then min-max scale of the whole volume to [-1, 1]
    (``ScaleIntensity(minv=-1, maxv=1)``; degenerate min==max -> constant minv).
    PET uses a fixed SUV scale instead: clip to [0, 20] SUVbw then ``suv/10 - 1``
    -> [-1, 1]. A fixed scale (not a per-image z-score) keeps SUV meaning identical
    across patients: SUV 10 maps to 0.0 and SUV 20 (the clip) to 1.0 in every scan,
    so the network sees absolute metabolic activity, which is what lesions are
    defined on; a per-image z-score would rescale each patient differently.

    Args:
        ct_hu: CT volume in Hounsfield units, numpy (x, y, z); 0 = outside the CT FOV.
        pet_suv: PET volume in SUVbw g/mL (AGENTS.md rule 8), same shape as ``ct_hu``.
    Returns:
        float32 array of shape [2, X, Y, Z]: channel 0 = normalised CT, channel 1 =
        scaled PET, both within [-1, 1].
    Raises:
        ValueError: if ``ct_hu`` and ``pet_suv`` have different shapes.
    """
    ct = np.asarray(ct_hu, dtype=np.float32)
    pet = np.asarray(pet_suv, dtype=np.float32)
    if ct.shape != pet.shape:
        raise ValueError(f"ct_hu shape {ct.shape} != pet_suv shape {pet.shape}")
    # --- CT, NormalizeIntensity(nonzero=True) semantics ---
    nz = ct != 0  # air / outside-FOV voxels are excluded from the normalisation stats
    ct_norm = ct.copy()
    if np.any(nz):
        sub = float(ct[nz].mean())  # mean over non-zero voxels only
        div = float(ct[nz].std())  # population std (ddof=0), same as MONAI torch.std(unbiased=False)
        if div == 0.0:
            div = 1.0  # MONAI guards a zero std so a constant volume does not divide by 0
        ct_norm[nz] = (ct[nz] - sub) / div  # only non-zero voxels are rescaled, zeros stay 0
    # else: no non-zero voxel -> MONAI returns the image unchanged (identity stats 0/1)
    # --- CT, ScaleIntensity(minv=-1, maxv=1): min-max of the whole volume to [-1,1] ---
    mina, maxa = float(ct_norm.min()), float(ct_norm.max())
    if mina == maxa:
        ct_norm = ct_norm * -1.0  # MONAI rescale_array: degenerate range -> arr * minv
    else:
        ct_norm = (ct_norm - mina) / (maxa - mina) * 2.0 - 1.0  # [mina, maxa] -> [-1, 1]
    # --- PET, fixed SUV scale: clip [0,20] then /10 - 1 -> [-1,1] ---
    pet_norm = np.clip(pet, 0.0, 20.0) / 10.0 - 1.0
    return np.stack([ct_norm, pet_norm]).astype(np.float32)  # [2,X,Y,Z], channel 0 = CT


def train_transforms(patch: tuple[int, int, int] = (96, 96, 96), pos: float = 2, neg: float = 1,
                     num_samples: int = 4) -> Compose:
    """MONAI dictionary transforms for training, on keys "image" / "label".

    The input data is already resampled to 3 mm RAS: "image" is [2,X,Y,Z] float,
    "label" is [1,X,Y,Z] uint8 (0 background, 1 lesion).

    Args:
        patch: crop size (x, y, z) in voxels at 3 mm; volumes are padded up to it first.
        pos, neg: pos/neg ratio of ``RandCropByPosNegLabeld``; lesions are a tiny
            fraction of whole-body voxels, so pos=2 / neg=1 oversamples
            lesion-centred crops ~2:1 while still seeing background.
        num_samples: number of patches sampled per volume.
    Returns:
        A ``Compose`` that maps one dict to a list of ``num_samples`` dicts with keys
        "image" / "label".
    """
    return Compose([
        SpatialPadd(keys=["image", "label"], spatial_size=patch),  # the cropper needs image >= patch
        RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=patch,
                               pos=pos, neg=neg, num_samples=num_samples),
        # random flip on each spatial axis, p=0.5: cheap 3D augmentation, and the data
        # is RAS so flipping is anatomically valid
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        # small intensity jitter on the image only (never the label), p=0.3 each:
        # factors=0.1 -> multiplicative factor in [-0.1, 0.1], offsets=0.1 -> additive in [-0.1, 0.1]
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.3),
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.3),
        EnsureTyped(keys=["image", "label"]),  # numpy -> torch tensors for the model
    ])


def val_transforms() -> Compose:
    """MONAI dictionary transforms for validation: deterministic, tensors only.

    Returns:
        A ``Compose`` with ``EnsureTyped`` on "image" / "label" only -- no crop and no
        augmentation, the whole volume is evaluated at once.
    """
    return Compose([EnsureTyped(keys=["image", "label"])])


def loss_fn() -> DiceCELoss:
    """Combined Dice + cross-entropy loss for 2-class lesion segmentation.

    Returns:
        ``DiceCELoss(to_onehot_y=True, softmax=True, include_background=True,
        lambda_dice=1.0, lambda_ce=1.0)``. ``to_onehot_y`` + ``softmax`` match the
        [B,2,X,Y,Z] logits vs [B,1,X,Y,Z] label layout. ``include_background=True`` is
        kept (not False) for stability: lesions occupy a tiny fraction of the voxels,
        so a background-free Dice is computed from very few voxels per patch and is
        noisy early in training, while the background term keeps both losses
        well-conditioned. The equal 1:1 weights are the standard DiceCE setting.
    """
    return DiceCELoss(to_onehot_y=True, softmax=True, include_background=True,
                      lambda_dice=1.0, lambda_ce=1.0)


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Binary Dice coefficient between a prediction and a ground-truth mask.

    Args:
        pred: predicted mask; any non-zero voxel counts as lesion.
        gt: ground-truth mask; any non-zero voxel counts as lesion.
    Returns:
        ``2*|pred & gt| / (|pred| + |gt|)`` in [0, 1]; 1.0 when both masks are empty
        (two empty masks agree perfectly by definition).
    """
    p = np.asarray(pred) != 0
    g = np.asarray(gt) != 0
    inter = int(np.count_nonzero(p & g))
    denom = int(np.count_nonzero(p)) + int(np.count_nonzero(g))
    if denom == 0:
        return 1.0  # both empty -> defined as perfect agreement
    return 2.0 * inter / denom


def fp_fn_volume_ml(pred: np.ndarray, gt: np.ndarray,
                    spacing_mm: tuple[float, float, float]) -> tuple[float, float]:
    """False-positive / false-negative lesion volumes in mL, autoPET definitions.

    A predicted 26-connected component counts as FP only if it has NO overlap with any
    gt voxel; a gt component counts as FN only if NO predicted voxel overlaps it
    (partial overlap = true positive, matching the autoPET lesion-level metric).

    Args:
        pred: predicted lesion mask (non-zero = lesion), numpy (x, y, z).
        gt: ground-truth lesion mask, same shape as ``pred``.
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one per numpy axis
            (AGENTS.md rule 8).
    Returns:
        ``(fp_ml, fn_ml)``: FP and FN volumes in mL, each = voxel count of the
        non-overlapping components * prod(spacing_mm) / 1000.
    """
    spacing = tuple(float(s) for s in spacing_mm)
    voxel_ml = float(np.prod(spacing)) / 1000.0  # mm^3 -> mL (AGENTS.md rule 8)
    pred_bin = np.asarray(pred) != 0
    gt_bin = np.asarray(gt) != 0
    pred_labels, n_pred = label_lesions(np.asarray(pred))  # 26-connected components (features.py)
    gt_labels, n_gt = label_lesions(np.asarray(gt))
    fp_vox = 0
    for lab in range(1, n_pred + 1):
        comp = pred_labels == lab
        if not np.any(gt_bin[comp]):  # component with zero gt overlap -> false positive
            fp_vox += int(np.count_nonzero(comp))
    fn_vox = 0
    for lab in range(1, n_gt + 1):
        comp = gt_labels == lab
        if not np.any(pred_bin[comp]):  # gt component with zero predicted overlap -> false negative
            fn_vox += int(np.count_nonzero(comp))
    return fp_vox * voxel_ml, fn_vox * voxel_ml
