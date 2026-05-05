# GatedCNN baseline — reproduction package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20036092.svg)](https://doi.org/10.5281/zenodo.20036092)

Public test release for the JASA-13580 reproducibility package. The archived
Zenodo record is available at https://doi.org/10.5281/zenodo.20036092.

Trained model artifact bundle shipped with the reply letter for JASA-S-26-00031.
This package lets a reviewer (a) load the trained Keras model, (b) run inference
on arbitrary audio, and (c) verify the metric pipeline on three short clips
shipped here.

## Files

| File | Purpose |
| --- | --- |
| `LDV_current.json` | Keras Functional-API architecture |
| `LDV_current.hdf5` | Trained weights |
| `audio_utils.py` | Shared STFT / iSTFT / Keras model helpers (uses `torch.stft` to match training) |
| `metrics.py` | SI-SDR (absolute + improvement) and NMSE (absolute + normalized) |
| `inference_demo.py` | Mono LDV `.wav` → stereo `.wav` |
| `verify_example.py` | Score the three shipped example pairs without re-running the model |
| `examples/` | Three 10-s LDV / MIC-ground-truth / model-prediction triples (~5 MB) |
| `config.yaml` | All audio, STFT, model, training hyperparameters + reference results |
| `convert_gatedcnn_to_keras.py` | The script that produced the .hdf5 / .json from the original PyTorch checkpoint |

## Environment

```text
Python 3.11
tensorflow >= 2.15
keras      >= 3.0
torch      >= 2.0     # used only for STFT / iSTFT (matches training)
numpy
scipy
soundfile
```

## Quick checks

### 1. Verify the metric pipeline (no model run, < 5 s)

```bash
python verify_example.py
```

Loads the three example triples, computes SI-SDR / NMSE, prints aggregates.

### 2. Run inference on an arbitrary mono LDV `.wav`

```bash
python inference_demo.py --in input_ldv.wav --out predicted_stereo.wav
```

## Metric definitions (read this if any number looks surprising)

The paper Tables use *improvement* / *normalized* metrics relative to a baseline,
not absolute values. The baseline is the mono LDV input duplicated to both
channels. Per utterance:

```
SI-SDR_dB(x, y) = 10 log10( ||s_target||² / ||e_noise||² )
                  with s_target = (<x,y>/||y||²) y, e_noise = x − s_target,
                  signals zero-meaned.
NMSE(x, y)      = ||x − y||² / ||y||²

# Paper "SI-SDR"  (improvement, in dB)
si_sdr_improvement_db = ½·[(SI-SDR_dB(est_L, ref_L) − SI-SDR_dB(LDV, ref_L)) +
                            (SI-SDR_dB(est_R, ref_R) − SI-SDR_dB(LDV, ref_R))]

# Paper "NMSE"   (normalized, dimensionless)
nmse_norm             = ½·[(NMSE(est_L, ref_L)/NMSE(LDV, ref_L)) +
                            (NMSE(est_R, ref_R)/NMSE(LDV, ref_R))]
```

These are then averaged across utterances. `nmse_norm < 1` means the model
outperforms the baseline; `si_sdr_improvement_db > 0` likewise.

## Reference results (from the shipped `.hdf5`)

| Split | SI-SDR improvement (dB) | NMSE_norm |
| --- | --- | --- |
| Inside  test (validation, 21 utt.) | −7.23 ± 8.27 | 0.456 ± 0.067 |
| Outside test (test,        21 utt.) | −8.74 ± 9.62 | 0.479 ± 0.041 |

(Best validation MSE on stacked LPS = 7.957 at epoch 73 / 400; NAdam, lr = 4e-4.)

The 3 shipped examples (10-s clips) yield NMSE_norm ≈ 0.47, which is consistent
with the inside-test 21-utterance number; the SI-SDR improvement is noisier on
3 short clips and should not be expected to match.

## Model summary

```
Input (None, 801, 1)
  -> InputGLU      (1   -> 512)  + BN + Dropout
  -> GatedBlock × 2 (512 -> 512) + BN + Dropout
  -> ResidualGated × 3 (512 -> 512) + BN + Dropout, residual = BN(GLU(x)) + x
  -> UpsampleGLU   (512 -> 512)  + BN + Dropout
  -> OutputGLU     (512 -> 2)    (no BN/Dropout)
```

- Each GLU = `Conv1D_value(...) * sigmoid(Conv1D_gate(...))`, kernel = 3, padding = same.
- Conv slides over the **frequency axis** (per-frame processing).
- Trainable parameters: **9,460,740**.
- The model is per-frame (no temporal receptive field). Long inputs are processed
  by stacking time frames into the batch axis (`predict_stereo_lps` chunks 256
  frames at a time).

## Loading the model in code

```python
from audio_utils import load_keras_model
model = load_keras_model("LDV_current.json", "LDV_current.hdf5")
```

`load_keras_model` works around Keras 3's enforced `.weights.h5` extension by
copying the shipped `.hdf5` to a temp file before calling `load_weights`.

## Troubleshooting

**`JIT compilation failed` / `libdevice not found`** when running on GPU:
TensorFlow's XLA JIT cannot find `libdevice.10.bc`. Either run on CPU
(`CUDA_VISIBLE_DEVICES="" python ...`) or point XLA at a directory containing
`nvvm/libdevice/libdevice.10.bc`:

```bash
export XLA_FLAGS=--xla_gpu_cuda_data_dir=/path/to/cuda_root
```

CPU is more than fast enough for `inference_demo.py` and `verify_example.py`.

**Keras warnings** like *"The structure of `inputs` doesn't match the expected
structure"* are benign Keras 3 messages about how the Functional model is
called and can be ignored.

## Notes for reviewers

- The model was originally trained in PyTorch (see `convert_gatedcnn_to_keras.py`
  for the source-of-truth definition). The Keras port reproduces the PyTorch
  forward pass with `max|diff| < 2e-6` on random input.
- Total Keras `count_params()` is 9,467,908 — the extra 7,168 over the trainable
  count are the `moving_mean` / `moving_variance` buffers of the seven
  BatchNormalization layers (7 × 2 × 512), non-trainable inference statistics.
- STFT in `audio_utils.py` uses `torch.stft` so the LPS features fed to the
  model are byte-for-byte identical to those used at training time. iSTFT is
  also done with `torch.istft`.
- Phase reconstruction: predicted LPS magnitudes are combined with the LDV
  input's phase, then iSTFT — there is no phase prediction.
