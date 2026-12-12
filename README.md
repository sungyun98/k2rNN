# k2rNN

k2rNN reconstructs an object from one single-shot far-field diffraction pattern in a single
forward pass, for time-resolved coherent diffraction imaging (CDI) at X-ray free-electron lasers
(XFELs). It is trained only on simulated patterns from **Diffraction model V2**, which includes
Ewald-sphere curvature, a complex refractive index, partial coherence, background and detector
artefacts and realistic masks, and it is applied to measured data without retraining.

Paper: [arXiv:2611.39181](https://arxiv.org/abs/2611.39181) (see [Citation](#citation)).

This repository contains:

- the `k2rnn` package: the networks **k2rNN** and **k2rNN-S** (StarNet S1 and S4 backbones),
  Diffraction model V2, training, evaluation metrics and the **optimized FP16 engines**
  (TensorRT);
- the pretrained weights and a demo notebook (`demo.ipynb`) on a measured pattern;
- **CDI Workbench** (`workbench/`), the graphical application that processes beamtime data from
  the raw detector frames to grouped, labelled and analysed reconstructions.

| Model | Backbone | Parameters | Throughput (optimized FP16 engine, one RTX 6000 Ada) |
|---|---|---|---|
| k2rNN | DINOv3 ConvNeXt-B | 102.4 M | 210 patterns/s |
| k2rNN-S | StarNet S1 / S4 | 6.9 M / 11.5 M | 1,240 patterns/s (S1) |

## Installation

k2rNN depends on the [PhaseRetrieval](https://github.com/sungyun98/PhaseRetrieval) package
(`phaseretrieval`, for alignment and iterative refinement), which is not on PyPI;
`requirements.txt` and `pip install -e .` install it from GitHub, pinned to the tested commit. Clone the repository and create the tested
environment:

```bash
git clone https://github.com/sungyun98/k2rNN.git
cd k2rNN
conda env create -f environment.yml   # environment "k2rnn"
# or, in an existing environment:
pip install -r requirements.txt && pip install -e .
```

Optional parts:

```bash
pip install -e ".[engine]"      # optimized FP16 engines (TensorRT, ModelOpt, ONNX, CuPy, Triton)
pip install -e ".[workbench]"   # CDI Workbench
pip install -e ".[vlm]"         # CDI Workbench: local vision-language model (Qwen3.5-9B)
pip install -e ".[sheets]"      # CDI Workbench: run-log import from Google Sheets
```

Tested with Python 3.12, PyTorch 2.14.0 (CUDA 12.6 build), timm 1.0.30, NumPy 2.5.3,
SciPy 1.18.1 and h5py 3.16.0 on NVIDIA RTX 6000 Ada GPUs. Minimum versions: Python 3.10,
PyTorch 2.4, timm 1.0.20. The models run on the CPU as well (slowly for k2rNN).

## Pretrained weights

| File | Model | Size | Where |
|---|---|---|---|
| `pretrained/k2rnn.pt` | k2rNN | 391 MB | download from [Google Drive](https://drive.google.com/file/d/1uo9wxmVgh5FOpk_i-y5DIQgrOBv3i5QY/view?usp=sharing) into `pretrained/` |
| `pretrained/k2rnn_s_starnet_s1.pt` | k2rNN-S (StarNet S1) | 27 MB | in this repository |
| `pretrained/k2rnn_s_starnet_s4.pt` | k2rNN-S (StarNet S4) | 45 MB | in this repository |

Check the download with `md5sum pretrained/k2rnn.pt`: `35054517bda536cd7cb022a8fd20b4d5`.

Each file stores the model configuration (`"config"`), the weights (`"model_state_dict"`, the
exponential moving average of the training run at its best validation step) and the number of
training steps (`"steps_run"`). The k2rNN weights derive from DINOv3 and are distributed under the
DINOv3 License (see [Licenses](#licenses)).

## Usage

```python
import numpy as np
import torch

from k2rnn import LoadModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LoadModel("pretrained/k2rnn_s_starnet_s1.pt", device)  # or pretrained/k2rnn.pt

z = np.load("examples/nanorod_cluster_1ps.npz")
data = torch.from_numpy(z["pattern"])[None, None].to(device)  # (N, 1, 512, 512), photons
mask = torch.from_numpy(z["mask"])[None, None].to(device)  # (N, 1, 512, 512), True = measured

with torch.no_grad():
    image = model(data, mask)  # (N, 1, 64, 64)
```

**Input.** Background-subtracted intensities in photon counts on a 512 x 512 grid with the zero
frequency (the beam centre) at pixel (256, 256), and a boolean mask that is True for measured
pixels (False under the beamstop, in detector gaps and at bad pixels). The models were trained
for an oversampling ratio of 8 per axis: the object must fit in the central 64 x 64 window of the
512 x 512 real-space grid. Bin measured patterns accordingly (the example is binned by 2).

**Output.** The real, non-negative projected phase of the object in the 64 x 64 window, scaled
so that its far field carries the measured photon count. Like every phase retrieval result, it is
defined up to a translation and the twin image (180-degree rotation).

On CUDA devices the models run their backbone, <i>k</i>-space ViT and refiner in BF16 automatically;
the Fourier transforms and the <i>k</i>-space mixers run in FP32.

## Demo

`demo.ipynb` reconstructs the example pattern (a cluster of gold nanorods 1 ps after optical
excitation, Fig. 5c of the paper) with k2rNN and with k2rNN-S S1 and S4, reports the data
consistency of each reconstruction (⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> and ⟨<i>D</i>⟩<sub><i>q</i></sub>), times the models and, if TensorRT is
installed, runs the optimized FP16 engines.

## Training

Training patterns are generated on the GPU, on the fly, by Diffraction model V2 from three
public data sets:

| Data set | Used for | Expected location (`--data-root`) |
|---|---|---|
| [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) (balanced split, raw idx files) | object shapes | `EMNIST/raw/emnist-balanced-{train,test}-images-idx3-ubyte` |
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (python version) | object densities | `cifar-100-python/{train,test}` |
| [NVIDIA Irregular Mask Dataset](https://nv-adlr.github.io/publication/partialconv-inpainting) | missing regions | see `scripts/make_datasets.py masks --help` |

Prepare the mask libraries, the validation set (500 patterns) and, for evaluation, the test set
(1,000 patterns) once; all three are generated deterministically and reproduce the paper's sets:

```bash
python scripts/make_datasets.py masks --irregular-mask-root IRREGULAR_MASKS --out MASKS
python scripts/make_datasets.py valid --data-root DATASETS --mask-root MASKS --out MASKS/valid.h5
python scripts/make_datasets.py test  --data-root DATASETS --mask-root MASKS --out MASKS/test.h5
```

Then train with `torchrun` (paper settings: 320,000 steps of 160 patterns, learning rate 5e-4,
0.2 times that for the pretrained backbone, EMA 0.9995):

```bash
# k2rNN on 4 GPUs (40 patterns per GPU)
torchrun --nproc_per_node 4 scripts/train.py --model k2rnn --out runs/k2rnn \
    --data-root DATASETS --mask-root MASKS --valid MASKS/valid.h5 --batch-per-gpu 40
# k2rNN-S (S1 or S4)
torchrun --nproc_per_node 4 scripts/train.py --model k2rnn-s1 --out runs/k2rnn-s1 \
    --data-root DATASETS --mask-root MASKS --valid MASKS/valid.h5 --batch-per-gpu 40 \
    --sync-bn --collapse-guard 5000
```

The pretrained backbone weights (DINOv3 ConvNeXt-B, StarNet S1/S4) are downloaded through timm
(`--backbone-weights hub`, the default) or read from a local `model.safetensors` file. GPUs with
less memory can use a smaller `--batch-per-gpu` together with `--accum`; nodes with different GPUs
can use different per-GPU batches (the gradients are weighted by each GPU's patterns). A run
resumes from `<out>/last.pt` when it is started again; `<out>/best.pt` (the EMA weights with the
highest validation PSNR) loads with `LoadModel`. In the paper, k2rNN trained for 47 h on
4 RTX 6000 Ada and 12 RTX 3090 GPUs, and k2rNN-S for 47–60 h on 4 RTX 6000 Ada GPUs.

## Evaluation

`scripts/evaluate.py` scores a checkpoint on the test set (`make_datasets.py test`, 1,000
patterns): each reconstruction is aligned with its ground truth for translation and the twin
image, then scored by PSNR and SSIM (after least-squares scaling) and by the data-consistency
metrics ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> and ⟨<i>D</i>⟩<sub><i>q</i></sub> (shell averages of the Fourier R-factor and of the Poisson deviance, with
the partial coherence fitted per pattern; `k2rnn.metrics`):

```bash
python scripts/evaluate.py --model pretrained/k2rnn.pt --data MASKS/test.h5 --output k2rnn.json
```

On one RTX 6000 Ada GPU, the pretrained models reproduce the values of the paper:

| Model | Mean PSNR | Mean SSIM | Median ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> | Median ⟨<i>D</i>⟩<sub><i>q</i></sub> |
|---|---|---|---|---|
| k2rNN | 34.53 dB | 0.945 | 0.211 | 1.26 |
| k2rNN-S S1 | 33.72 dB | 0.943 | 0.212 | 1.29 |
| k2rNN-S S4 | 34.32 dB | 0.948 | 0.211 | 1.27 |
| Ground truth | — | — | 0.207 | 1.22 |

The networks run in BF16 on the GPU, so other GPU models give slightly different values. For
measured patterns, `k2rnn.metrics.DataConsistency(x, counts, mask, background=...)` computes ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub>
and ⟨<i>D</i>⟩<sub><i>q</i></sub> against the measured counts with a known background, as in the demo.

**DPR++.** The paper also compares k2rNN with DPR++, the DPR network retrained with the training
scheme of k2rNN on Diffraction model V2. Its weights (`dpr_plusplus_diffv2_20261026.pt`) and code are
in the [DPR repository](https://github.com/sungyun98/DPR).

## Optimized FP16 engines

The optimized FP16 engines run k2rNN and k2rNN-S with NVIDIA TensorRT: the networks in FP16, the
physics (field-to-period transform, <i>k</i>-space mixers, output scaling) in FP32, and every spectral
branch of the <i>r</i>-space FFC refiner as one TensorRT plugin of hand-written FFT and mixing kernels,
replayed as a CUDA graph. On one RTX 6000 Ada GPU, k2rNN-S S1 runs at 1,240 patterns/s,
k2rNN-S S4 at 1,055 patterns/s and k2rNN at 210 patterns/s at their best batch sizes.

**Install.** `pip install -e ".[engine]"` installs TensorRT, NVIDIA ModelOpt, ONNX, ONNX Runtime
(GPU), ONNX GraphSurgeon, CuPy and Triton. Tested with TensorRT 11.4, ModelOpt 0.47, PyTorch 2.14
(CUDA 12.6), CuPy 14.2 and Triton 3.8. The kernels are compiled at the first run (NVRTC and
Triton).

**Prebuilt engines.**

| File | Model | Size | Where |
|---|---|---|---|
| `engines/k2rnn_fp16_ada.plan` | k2rNN | 218 MB | download from [Google Drive](https://drive.google.com/file/d/1nhbaweAN7j6sYoTXZwZSydMexo4q9gj5/view?usp=sharing) into `engines/` |
| `engines/k2rnn_s_starnet_s1_fp16_ada.plan` | k2rNN-S S1 | 26 MB | in this repository |
| `engines/k2rnn_s_starnet_s4_fp16_ada.plan` | k2rNN-S S4 | 35 MB | in this repository |

Check the download with `md5sum engines/k2rnn_fp16_ada.plan`: `1b6e4b656093bb426d943fafc50d0c03`.
They were built with TensorRT 11.4 on an RTX 6000 Ada (Ada Lovelace, compute capability 8.9). A
TensorRT engine loads only with the TensorRT version it was built with and on GPUs of the same
architecture, and it is tuned for the GPU it was built on. For other GPUs or TensorRT versions,
build the engines yourself.

**Build.** One command builds the engine of a checkpoint for the GPU it runs on, in about
4 minutes. The value ranges that decide which nodes stay in FP32 come from calibration patterns
of Diffraction model V2 (512 training-split patterns with generator seed 7000, of which the
4 brightest are used), simulated from the data sets of the [Training](#training) section:

```bash
python scripts/build_engine.py --model pretrained/k2rnn.pt \
    --out engines/k2rnn_fp16_ada.plan --data-root DATASETS --mask-root MASKS
python scripts/build_engine.py --model pretrained/k2rnn_s_starnet_s1.pt \
    --out engines/k2rnn_s_starnet_s1_fp16_ada.plan --data-root DATASETS --mask-root MASKS
```

`--calibration FILE` takes the calibration patterns from a file instead (NPZ with `data` and
`mask`, or HDF5 with `input` and `mask`). Engines accept batches of 1–64 and are tuned for
batch 3 (k2rNN) or 8 (k2rNN-S), their best batch sizes (`--opt-batch`). To measure the
throughput at batch sizes 1–64:

```bash
python scripts/build_engine.py --out engines/k2rnn_s_starnet_s1_fp16_ada.plan --benchmark
```

**Use.**

```python
from k2rnn.engine import EngineModel

engine = EngineModel("engines/k2rnn_s_starnet_s1_fp16_ada.plan")
image = engine(data, mask)  # (N, 1, 512, 512) counts and mask -> (N, 1, 64, 64) on the GPU
```

Engine outputs differ from the PyTorch model (BF16) at the level of FP16 rounding, and repeated
builds can differ slightly because TensorRT selects kernels by timing.

## CDI Workbench

CDI Workbench (`workbench/`) is a local web application for beamtime data. It runs the seven
processing steps of the paper from the raw detector frames, (1) indexing the shots by delay and
pump setting, (2) the beam centre and frame statistics, (3) preprocessing and compressed caches,
(4) the global gain for photon conversion, (5) background estimation and hit finding,
(6) reconstruction of the hits by k2rNN with ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub>, ⟨<i>D</i>⟩<sub><i>q</i></sub> and embeddings, and (7) grouping by
k-means clustering, and offers the views to inspect, label (single or multiple particles, or
non-hits), refine (iterative phase retrieval) and export the hits, with a basic first overview of
their shape and orientation per delay (the delay tree; not a finished analysis). An
optional local vision-language model (Qwen3.5-9B) names groups and powers an assistant. It ships
with the detector codes of the JUNGFRAU 4M at PAL-XFEL (2020A–2026B).

```bash
pip install -e ".[workbench]"            # optionally also [vlm] and [sheets]
python -m workbench.app --state workbench_state --logs workbench_logs --port 8765
```

See [`workbench/README.md`](workbench/README.md) for the installation, the configuration, the
processing steps, the optional VLM and Google Sheets import, and how to add a detector.

## Repository layout

| Path | Content |
|---|---|
| `k2rnn/model.py` | k2rNN and k2rNN-S (`K2rNN`, `CONFIGS`, `LoadModel`) |
| `k2rnn/diffraction.py`, `k2rnn/data.py` | Diffraction model V2; training stream, validation and test sets |
| `k2rnn/losses.py`, `k2rnn/train.py` | training loss and training loop |
| `k2rnn/metrics.py` | PSNR, SSIM, ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> and ⟨<i>D</i>⟩<sub><i>q</i></sub> with the partial-coherence fit |
| `k2rnn/engine/` | optimized FP16 engines: export, kernels, TensorRT plugin, build, runtime |
| `scripts/` | `make_datasets.py`, `train.py`, `evaluate.py`, `build_engine.py` |
| `workbench/` | CDI Workbench (application, processing steps, detector codes) |
| `demo.ipynb`, `examples/` | demo notebook and the example pattern |
| `pretrained/`, `engines/` | weights and optimized FP16 engines (k2rNN's downloaded separately) |
| `tests/` | tests (`pytest tests`; GPU and TensorRT tests are skipped without them) |

## Citation

When using k2rNN, k2rNN-S, Diffraction model V2 or CDI Workbench, please cite:

> S. Y. Lee, E. Park, S. Kim, J. Choi, S.-P. Heo, J. Hwang, D. G. Jang, D. Nam, S. Kim, and C. Song,
> Accurate non-iterative phase retrieval for time-resolved coherent diffraction imaging at X-ray
> free-electron lasers, arXiv:2611.39181 (2026). <https://arxiv.org/abs/2611.39181>

```bibtex
@misc{lee2026accuratenoniterativephaseretrieval,
  title         = {Accurate non-iterative phase retrieval for time-resolved coherent diffraction imaging at X-ray free-electron lasers},
  author        = {Lee, Sung Yun and Park, Eunyoung and Kim, Sinwoo and Choi, Jungchan and Heo, Seung-Phil and Hwang, Junha and Jang, Do Geun and Nam, Daewoong and Kim, Sangsoo and Song, Changyong},
  year          = {2026},
  eprint        = {2611.39181},
  archivePrefix = {arXiv},
  primaryClass  = {physics.app-ph},
  url           = {https://arxiv.org/abs/2611.39181}
}
```

## Licenses

| Part | License |
|---|---|
| Source code | BSD 2-Clause License (`LICENSE.txt`) |
| k2rNN weights (`pretrained/k2rnn.pt`) and its optimized FP16 engine | DINOv3 License (`LICENSES/DINOv3-LICENSE.md`); they derive from the DINOv3 ConvNeXt-B weights |
| k2rNN-S weights and engines | BSD 2-Clause License; they derive from the StarNet ImageNet-1k weights, Apache License 2.0 (`LICENSES/StarNet-Apache-2.0.txt`) |
| Example data (`examples/`) | CC BY 4.0 (`examples/LICENSE.md`) |

Not distributed with this repository: the pretrained backbone weights (DINOv3, StarNet), the
Qwen3.5-9B weights used optionally by CDI Workbench (Apache License 2.0) and the training data
sets (EMNIST, CIFAR-100, NVIDIA Irregular Mask Dataset); please follow their terms.

## Contact

Sung Yun Lee, sungyun98@g.postech.edu
