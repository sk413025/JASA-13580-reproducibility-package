"""
Convert the trained PyTorch GatedCNN (JASA reply baseline) to a Keras
Functional-API model and save it as LDV_current.hdf5 + LDV_current.json,
mirroring the artifact pair shipped previously as LDV0704.{hdf5,json}.

The source PyTorch model:
  /home/sbplab/Eric Chao/GatedCNN/models/gated_cnn.py  (class GatedCNN)
  checkpoint: /home/sbplab/Eric Chao/GatedCNN/checkpoints/gatedcnn_20251222_221252/best_model.pt

Mapping (per-frame, channels-last in Keras):
  PyTorch Conv1d(in,out,k=3,p=1)  ->  Keras Conv1D(out, 3, padding='same')
    weight  [out,in,k]  -> kernel  [k,in,out]   (np.transpose(2,1,0))
  PyTorch BatchNorm1d(num)        ->  Keras BatchNormalization(epsilon=1e-5)
    weight,bias,running_mean,running_var -> gamma,beta,moving_mean,moving_variance
  GLU = Multiply(value, sigmoid(gate))
  ResidualGatedBlock = (BN(GLU(x)) + x)   # NB: this is the new PyTorch design,
                                          # not the original LDV0704 residual form.
"""
import os
import sys
import json
import numpy as np

# Force CPU; we only need a forward pass for verification.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
import tensorflow as tf
from tensorflow import keras
from keras import layers, Model, Input

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT   = "/home/sbplab/Eric Chao"
CKPT_PATH   = os.path.join(REPO_ROOT, "GatedCNN/checkpoints/gatedcnn_20251222_221252/best_model.pt")
OUT_DIR     = os.path.join(REPO_ROOT, "Reply letter")
OUT_HDF5    = os.path.join(OUT_DIR, "LDV_current.hdf5")
OUT_JSON    = os.path.join(OUT_DIR, "LDV_current.json")

# Mirror configs/config_jasa.yaml (n_fft=1600 -> freq_bins=801).
FREQ_BINS         = 801
HIDDEN            = 512
NUM_GATED_BLOCKS  = 2
NUM_RES_BLOCKS    = 3
KERNEL            = 3
DROPOUT           = 0.1
BN_EPS            = 1e-5  # PyTorch BatchNorm1d default; Keras default is 1e-3.

# Need PyTorch model class to load state_dict and run a verification forward.
sys.path.insert(0, os.path.join(REPO_ROOT, "GatedCNN"))
from models.gated_cnn import GatedCNN  # noqa: E402

# ---------------------------------------------------------------------------
# Build Keras model with the same topology as the PyTorch GatedCNN
# ---------------------------------------------------------------------------
def gated_block(x, out_ch, name):
    val  = layers.Conv1D(out_ch, KERNEL, padding="same",
                         name=f"{name}_conv_value")(x)
    gate = layers.Conv1D(out_ch, KERNEL, padding="same", activation="sigmoid",
                         name=f"{name}_conv_gate")(x)
    g    = layers.Multiply(name=f"{name}_glu")([val, gate])
    g    = layers.BatchNormalization(epsilon=BN_EPS, name=f"{name}_bn")(g)
    g    = layers.Dropout(DROPOUT, name=f"{name}_dropout")(g)
    return g

def residual_block(x, out_ch, name):
    val  = layers.Conv1D(out_ch, KERNEL, padding="same",
                         name=f"{name}_conv_value")(x)
    gate = layers.Conv1D(out_ch, KERNEL, padding="same", activation="sigmoid",
                         name=f"{name}_conv_gate")(x)
    g    = layers.Multiply(name=f"{name}_glu")([val, gate])
    g    = layers.BatchNormalization(epsilon=BN_EPS, name=f"{name}_bn")(g)
    g    = layers.Dropout(DROPOUT, name=f"{name}_dropout")(g)
    return layers.Add(name=f"{name}_residual")([g, x])

def output_glu(x, out_ch, name="output_layer"):
    val  = layers.Conv1D(out_ch, KERNEL, padding="same",
                         name=f"{name}_conv_value")(x)
    gate = layers.Conv1D(out_ch, KERNEL, padding="same", activation="sigmoid",
                         name=f"{name}_conv_gate")(x)
    return layers.Multiply(name=f"{name}_glu")([val, gate])

inp = Input(shape=(FREQ_BINS, 1), name="input")
h = gated_block(inp, HIDDEN, "input_layer")
for i in range(NUM_GATED_BLOCKS):
    h = gated_block(h, HIDDEN, f"gated_block_{i}")
for i in range(NUM_RES_BLOCKS):
    h = residual_block(h, HIDDEN, f"residual_block_{i}")
h = gated_block(h, HIDDEN, "upsample_layer")
out = output_glu(h, 2, "output_layer")

keras_model = Model(inp, out, name="GatedCNN")
print(f"[Keras] params: {keras_model.count_params():,}")

# ---------------------------------------------------------------------------
# Load PyTorch checkpoint
# ---------------------------------------------------------------------------
ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
sd   = ckpt["model_state_dict"]
print(f"[PyTorch] loaded {CKPT_PATH}")
print(f"[PyTorch] best_val_loss={ckpt.get('best_val_loss')} epoch={ckpt.get('epoch')}")

# ---------------------------------------------------------------------------
# Weight transfer
# ---------------------------------------------------------------------------
def conv_weights(prefix):
    """PyTorch Conv1d weight [out,in,k] -> Keras Conv1D kernel [k,in,out]."""
    w = sd[f"{prefix}.weight"].numpy()
    b = sd[f"{prefix}.bias"].numpy()
    return [np.transpose(w, (2, 1, 0)), b]

def bn_weights(prefix):
    return [
        sd[f"{prefix}.weight"].numpy(),         # gamma
        sd[f"{prefix}.bias"].numpy(),           # beta
        sd[f"{prefix}.running_mean"].numpy(),   # moving_mean
        sd[f"{prefix}.running_var"].numpy(),    # moving_variance
    ]

def transfer_block(keras_name_prefix, pt_name_prefix, has_bn=True):
    keras_model.get_layer(f"{keras_name_prefix}_conv_value").set_weights(
        conv_weights(f"{pt_name_prefix}.glu.conv_value"))
    keras_model.get_layer(f"{keras_name_prefix}_conv_gate").set_weights(
        conv_weights(f"{pt_name_prefix}.glu.conv_gate"))
    if has_bn:
        keras_model.get_layer(f"{keras_name_prefix}_bn").set_weights(
            bn_weights(f"{pt_name_prefix}.norm"))

transfer_block("input_layer",    "input_layer",      has_bn=True)
for i in range(NUM_GATED_BLOCKS):
    transfer_block(f"gated_block_{i}",    f"gated_blocks.{i}",    has_bn=True)
for i in range(NUM_RES_BLOCKS):
    transfer_block(f"residual_block_{i}", f"residual_blocks.{i}", has_bn=True)
transfer_block("upsample_layer", "upsample_layer",   has_bn=True)

# Output layer is a bare GLU (no BN/dropout) in PyTorch.
keras_model.get_layer("output_layer_conv_value").set_weights(
    [np.transpose(sd["output_layer.conv_value.weight"].numpy(), (2, 1, 0)),
     sd["output_layer.conv_value.bias"].numpy()])
keras_model.get_layer("output_layer_conv_gate").set_weights(
    [np.transpose(sd["output_layer.conv_gate.weight"].numpy(), (2, 1, 0)),
     sd["output_layer.conv_gate.bias"].numpy()])

print("[transfer] weights copied")

# ---------------------------------------------------------------------------
# Verification: same input through both models, compare outputs
# ---------------------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)

pt_model = GatedCNN(in_channels=1, out_channels=2, freq_bins=FREQ_BINS,
                    hidden_channels=HIDDEN,
                    num_gated_blocks=NUM_GATED_BLOCKS,
                    num_residual_blocks=NUM_RES_BLOCKS,
                    kernel_size=KERNEL, dropout=DROPOUT)
pt_model.load_state_dict(sd)
pt_model.eval()

B, T = 2, 5
x_np = np.random.randn(B, FREQ_BINS, T).astype("float32")

# PyTorch path: [B,1,F,T] -> [B,2,F,T]
with torch.no_grad():
    x_pt = torch.from_numpy(x_np).unsqueeze(1)
    y_pt = pt_model(x_pt).numpy()                       # [B,2,F,T]
y_pt_per_frame = np.transpose(y_pt, (0, 3, 2, 1)).reshape(B * T, FREQ_BINS, 2)

# Keras path: [B*T, F, 1] -> [B*T, F, 2]
x_kr = np.transpose(x_np, (0, 2, 1)).reshape(B * T, FREQ_BINS, 1)
y_kr = keras_model(x_kr, training=False).numpy()        # [B*T,F,2]

abs_diff = np.abs(y_pt_per_frame - y_kr)
print(f"[verify] max|diff|={abs_diff.max():.3e}  mean|diff|={abs_diff.mean():.3e}")
assert abs_diff.max() < 1e-4, "Keras vs PyTorch outputs diverge!"

# ---------------------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------------------
arch_json = keras_model.to_json()
with open(OUT_JSON, "w") as f:
    f.write(arch_json)
print(f"[save] architecture -> {OUT_JSON}  ({len(arch_json)} bytes)")

# Keras 3 enforces `.weights.h5`; save there, then mirror to `.hdf5`
# (the file is identical h5 binary; only the extension differs).
import shutil
tmp_h5 = OUT_HDF5.replace(".hdf5", ".weights.h5")
keras_model.save_weights(tmp_h5)
shutil.copyfile(tmp_h5, OUT_HDF5)
os.remove(tmp_h5)
print(f"[save] weights      -> {OUT_HDF5}  ({os.path.getsize(OUT_HDF5):,} bytes)")

# Sanity: load arch+weights into a fresh model and recheck.
fresh = keras.models.model_from_json(arch_json)
# load_weights also wants `.weights.h5`; recreate the temp.
shutil.copyfile(OUT_HDF5, tmp_h5)
fresh.load_weights(tmp_h5)
os.remove(tmp_h5)
y_kr2 = fresh(x_kr, training=False).numpy()
print(f"[reload] max|diff|={np.abs(y_kr - y_kr2).max():.3e}")
print("DONE.")
