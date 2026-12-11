"""Tests for petct.seg on small synthetic tensors (AGENTS.md rule 6: no raw data on the Mac).

The whole module is skipped if torch or monai is not installed (importorskip below),
so the rest of the suite still runs in environments without the DL stack.
Seeds are explicit (AGENTS.md rule 7, default 42). Spacing is (2.0, 2.0, 2.0) mm
unless stated, so one voxel = 8 mm^3 = 0.008 mL.
"""
from __future__ import annotations

import numpy as np  # synthetic voxel arrays
import pytest  # approx / raises / importorskip

torch = pytest.importorskip("torch")  # petct.seg needs torch: skip this module if absent
monai = pytest.importorskip("monai")  # petct.seg needs monai: skip this module if absent
from monai.losses import DiceCELoss  # type check of loss_fn()
from monai.networks.nets import SegResNet  # the fake "wholeBody bundle" checkpoint

from petct.seg import (build_model, dice_score, fp_fn_volume_ml, loss_fn,
                       preprocess_arrays, set_stage, train_transforms, val_transforms)

SEED = 42  # explicit seed for every random draw (AGENTS.md rule 7)


def _fake_bundle_state_dict() -> dict:
    """Randomly initialised state_dict of the 1-channel/105-class wholeBody bundle config."""
    torch.manual_seed(SEED)  # deterministic fake "pretrained" weights
    bundle = SegResNet(spatial_dims=3, in_channels=1, out_channels=105, init_filters=32,
                       blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
    return bundle.state_dict()


def test_build_model_none_forward_shape():
    """Claim: build_model(None) returns a 2-channel/2-class SegResNet whose forward on a [1,2,32,32,32] input gives [1,2,32,32,32]."""
    torch.manual_seed(SEED)
    model = build_model(None)
    model.eval()  # dropout off: shape check only, no randomness in the output
    with torch.no_grad():
        out = model(torch.zeros(1, 2, 32, 32, 32))
    assert tuple(out.shape) == (1, 2, 32, 32, 32)


def test_build_model_pretrained_input_adaptation(tmp_path):
    """Claim: loading a saved 1ch/105cls state_dict maps convInit channel 0 to the pretrained CT kernel and channel 1 to pet_init_scale * it, copies a non-head backbone weight unchanged, and leaves the head at 2 classes; the {"state_dict": ...} wrapper form loads too."""
    pre = _fake_bundle_state_dict()
    raw_path = tmp_path / "wholebody_lowres.pt"
    torch.save(pre, str(raw_path))  # raw state_dict form
    model = build_model(str(raw_path), pet_init_scale=0.5)
    sd = model.state_dict()
    w = sd["convInit.conv.weight"]
    assert tuple(w.shape) == (32, 2, 3, 3, 3)  # 1 input channel expanded to CT+PET
    torch.testing.assert_close(w[:, 0], pre["convInit.conv.weight"][:, 0])  # CT channel = pretrained
    torch.testing.assert_close(w[:, 1], pre["convInit.conv.weight"][:, 0] * 0.5)  # PET channel = scaled
    # a non-head, non-input weight must be copied verbatim (no silent mismatch)
    torch.testing.assert_close(sd["down_layers.1.0.conv.weight"], pre["down_layers.1.0.conv.weight"])
    assert tuple(sd["conv_final.2.conv.weight"].shape) == (2, 32, 1, 1, 1)  # head re-init to 2 classes
    assert tuple(sd["conv_final.2.conv.bias"].shape) == (2,)
    # wrapper form {"state_dict": ...} with the default pet_init_scale=0.5
    wrapped_path = tmp_path / "wrapped.pt"
    torch.save({"state_dict": pre}, str(wrapped_path))
    model2 = build_model(str(wrapped_path))
    torch.testing.assert_close(model2.state_dict()["convInit.conv.weight"], w)  # identical adaptation


def test_build_model_rejects_foreign_checkpoint(tmp_path):
    """Claim: a checkpoint whose shapes do not match the bundle (here: 4 input channels) fails the assertion instead of loading silently."""
    torch.manual_seed(SEED)
    foreign = SegResNet(spatial_dims=3, in_channels=4, out_channels=2, init_filters=32,
                        blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
    path = tmp_path / "foreign.pt"
    torch.save(foreign.state_dict(), str(path))
    with pytest.raises(AssertionError):
        build_model(str(path))


def test_set_stage_freeze_counts():
    """Claim: stage A trains only convInit + conv_final parameters (strictly fewer than stage B), stage B makes every parameter trainable, and an unknown stage raises ValueError."""
    model = build_model(None)
    n_a = set_stage(model, "A")
    trainable_a = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable_a  # the input conv and head are trainable, not nothing
    assert all(n.startswith("convInit") or n.startswith("conv_final") for n in trainable_a)
    n_b = set_stage(model, "B")
    n_all = sum(p.numel() for p in model.parameters())
    assert n_a < n_b  # stage A freezes the backbone
    assert n_b == n_all  # stage B == all params
    with pytest.raises(ValueError):
        set_stage(model, "C")


def test_preprocess_arrays_ranges_and_pet_mapping():
    """Claim: preprocess_arrays returns float32 [2,X,Y,Z] with both channels in [-1,1]; the PET channel is exactly clip(suv,0,20)/10-1 (SUV 10 -> 0.0, SUV 30 -> 1.0 via the clip); the CT channel equals the MONAI nonzero z-score + min-max to [-1,1]; mismatched shapes raise ValueError."""
    rng = np.random.default_rng(SEED)
    shape = (12, 12, 12)
    ct = rng.normal(-200.0, 300.0, size=shape).astype(np.float32)  # HU-ish body values
    ct[:2, :2, :2] = 0.0  # background voxels, excluded from the CT stats
    pet = rng.uniform(0.0, 30.0, size=shape).astype(np.float32)  # SUVbw, some above the clip
    pet[3, 3, 3] = 10.0
    pet[4, 4, 4] = 30.0
    out = preprocess_arrays(ct, pet)
    assert out.dtype == np.float32
    assert out.shape == (2,) + shape
    assert out.min() >= -1.0 - 1e-6 and out.max() <= 1.0 + 1e-6  # both channels within [-1,1]
    # PET channel: exact fixed mapping, independent of the image statistics
    expected_pet = np.clip(pet, 0.0, 20.0) / 10.0 - 1.0
    assert np.allclose(out[1], expected_pet, atol=1e-6)
    assert out[1][3, 3, 3] == pytest.approx(0.0, abs=1e-6)  # SUV 10 -> 0.0
    assert out[1][4, 4, 4] == pytest.approx(1.0, abs=1e-6)  # SUV 30 clipped to 20 -> 1.0
    # CT channel: z-score over non-zero voxels, then min-max of the whole volume to [-1,1]
    ct64 = ct.astype(np.float64)
    nz = ct64 != 0
    z = ct64.copy()
    z[nz] = (ct64[nz] - ct64[nz].mean()) / ct64[nz].std()  # population std, zeros stay 0
    expected_ct = (z - z.min()) / (z.max() - z.min()) * 2.0 - 1.0
    assert np.allclose(out[0], expected_ct, atol=1e-5)  # float32 vs float64 tolerance
    with pytest.raises(ValueError):
        preprocess_arrays(ct, pet[:-1])  # shape mismatch must raise


def test_train_transforms_patch_count_shape_channels():
    """Claim: train_transforms(patch=(32,32,32), num_samples=4) on a 24^3 volume (padded to 32 by SpatialPadd) yields exactly 4 dicts, each with image [2,32,32,32] and label [1,32,32,32]."""
    rng = np.random.default_rng(SEED)
    image = rng.normal(0.0, 1.0, size=(2, 24, 24, 24)).astype(np.float32)
    label = np.zeros((1, 24, 24, 24), dtype=np.uint8)
    label[0, 8:12, 8:12, 8:12] = 1  # one lesion blob so positive (lesion-centred) crops exist
    tf = train_transforms(patch=(32, 32, 32), pos=2, neg=1, num_samples=4)
    tf.set_random_state(seed=SEED)  # deterministic crop centres / flips (AGENTS.md rule 7)
    out = tf({"image": image, "label": label})
    assert isinstance(out, list) and len(out) == 4  # RandCropByPosNegLabeld returns one dict per sample
    for item in out:
        assert tuple(item["image"].shape) == (2, 32, 32, 32)  # 2 channels, patch size per axis
        assert tuple(item["label"].shape) == (1, 32, 32, 32)


def test_val_transforms_ensure_typed_only():
    """Claim: val_transforms converts image/label to tensors and keeps shapes unchanged (no crop, no augmentation)."""
    image = np.zeros((2, 8, 8, 8), dtype=np.float32)
    label = np.zeros((1, 8, 8, 8), dtype=np.uint8)
    out = val_transforms()({"image": image, "label": label})
    assert torch.is_tensor(out["image"]) and torch.is_tensor(out["label"])
    assert tuple(out["image"].shape) == (2, 8, 8, 8)
    assert tuple(out["label"].shape) == (1, 8, 8, 8)


def test_loss_fn_is_dice_ce_with_background():
    """Claim: loss_fn() returns a DiceCELoss with softmax + to_onehot_y + include_background=True and lambda_dice = lambda_ce = 1, and it evaluates to a finite scalar on a [1,2,8,8,8] logits vs [1,1,8,8,8] label pair."""
    loss = loss_fn()
    assert isinstance(loss, DiceCELoss)
    assert loss.dice.softmax is True and loss.dice.to_onehot_y is True
    assert loss.dice.include_background is True
    assert loss.lambda_dice == 1.0 and loss.lambda_ce == 1.0
    torch.manual_seed(SEED)
    val = loss(torch.randn(1, 2, 8, 8, 8), torch.randint(0, 2, (1, 1, 8, 8, 8)))
    assert torch.isfinite(val).item()


def test_dice_score_perfect_disjoint_empty():
    """Claim: dice_score is 1.0 for identical masks, 0.0 for disjoint masks, and 1.0 when both masks are empty (both-empty = perfect agreement)."""
    a = np.zeros((10, 10, 10), dtype=np.uint8)
    a[2:5, 2:5, 2:5] = 1
    assert dice_score(a, a) == pytest.approx(1.0)
    b = np.zeros((10, 10, 10), dtype=np.uint8)
    b[7:9, 7:9, 7:9] = 1  # disjoint from a
    assert dice_score(a, b) == pytest.approx(0.0)
    assert dice_score(np.zeros((4, 4, 4)), np.zeros((4, 4, 4))) == 1.0


def test_fp_fn_volume_ml_toy_components():
    """Claim: at spacing (2,2,2) mm (voxel = 0.008 mL) with one TP, one FP and one FN 3x3x3 cube (27 voxels each), fp_fn_volume_ml returns exactly (0.216, 0.216) mL."""
    spacing = (2.0, 2.0, 2.0)
    gt = np.zeros((20, 20, 20), dtype=np.uint8)
    gt[2:5, 2:5, 2:5] = 1  # TP cube: predicted exactly
    gt[10:13, 10:13, 10:13] = 1  # FN cube: no predicted voxel overlaps it
    pred = np.zeros((20, 20, 20), dtype=np.uint8)
    pred[2:5, 2:5, 2:5] = 1  # TP cube
    pred[15:18, 15:18, 15:18] = 1  # FP cube: no gt voxel overlaps it
    fp_ml, fn_ml = fp_fn_volume_ml(pred, gt, spacing)
    assert fp_ml == pytest.approx(27 * 8 / 1000)  # 27 voxels * 8 mm^3 / 1000 = 0.216 mL
    assert fn_ml == pytest.approx(27 * 8 / 1000)
