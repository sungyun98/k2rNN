"""Build the data of diffraction model V2: mask libraries, validation set and test set.

Subcommands
-----------
``masks``
    Bit-packed mask libraries from the NVIDIA Irregular Mask Dataset (public download:
    ``irregular_mask.zip`` with the training masks and ``test_mask.zip`` with the test masks,
    extracted into one directory, ``--irregular-mask-root``)::

        <irregular-mask-root>/irregular_mask/disocclusion_img_mask/*.png  (55,116 masks)
        <irregular-mask-root>/mask/testing_mask_dataset/*.png             (12,000 masks)

    The augmentations of DPR's irregular masks are reproduced except DPR's central rectangle
    (diffraction model V2 adds its own beamstop at the true beam centre):

    - training (960 x 640 px; 96,000 masks drawn with replacement from the sorted files): binarize
      at 0.6, grow the missing regions by a square minimum filter of size 9-49 px (outside counts
      as measured), rotate by -90-90 deg (nearest neighbour, fill value 1, so the rotated-out
      corners become missing), random 512 x 512 crop, threshold at 0.6;
    - test (512 x 512 px, white = missing): binarize at 0.6 and invert, no augmentation.

    Masks with less than half of the pixels measured become all measured. Output in ``--out``:
    ``masks_train_96000.npy`` and ``masks_test_12000.npy``, uint8 ``(N, 512 * 512 / 8)``, each
    mask flattened and bit-packed with ``bitorder='little'``, True = measured. All draws come
    from ``numpy.random.default_rng(5)`` and per-mask seeds, so the libraries do not depend on
    the number of workers.

``valid`` / ``test``
    The validation set (500 patterns, split ``'valid'``, seed 5555) or the test set (1,000
    patterns, split ``'test'``, seed 6000) as HDF5 (see `k2rnn.data`), from EMNIST (balanced
    split, raw idx files) and CIFAR-100 (python version) below ``--data-root``::

        <data-root>/EMNIST/raw/emnist-balanced-{train,test}-images-idx3-ubyte
        <data-root>/cifar-100-python/{train,test}

    and the mask libraries in ``--mask-root``. The paper's sets were generated on a CUDA GPU
    (``--device cuda``); the random streams of CPU and GPU generators differ, and a bit-exact
    copy may also need the same GPU architecture and PyTorch version.

Examples
--------
::

    python scripts/make_datasets.py masks --irregular-mask-root datasets/irregular-mask \\
        --out datasets/masks
    python scripts/make_datasets.py valid --data-root datasets --mask-root datasets/masks \\
        --out datasets/valid.h5
    python scripts/make_datasets.py test --data-root datasets --mask-root datasets/masks \\
        --out datasets/test.h5

The ``masks`` subcommand needs Pillow and SciPy.
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAIN_DIR = "irregular_mask/disocclusion_img_mask"
TEST_DIR = "mask/testing_mask_dataset"
N = 512  # mask size, px
MASK_SEED = 5


def _save_npy(path: str, arr: np.ndarray) -> None:
    """``np.save`` to a temporary file, renamed when complete."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _finish(valid: np.ndarray) -> np.ndarray:
    """All measured if less than half is measured; flattened and bit-packed (little order)."""
    if valid.mean() < 0.5:
        valid[:] = True
    return np.packbits(valid.reshape(-1), bitorder="little")


def TrainMask(args: tuple[str, int]) -> np.ndarray:
    """One augmented training mask.

    Parameters
    ----------
    args : (str, int)
        PNG file of an NVIDIA training mask (960 x 640 px, black = missing) and the seed of
        its augmentation.

    Returns
    -------
    numpy.ndarray
        Bit-packed mask ``(512 * 512 / 8,)`` uint8, True = measured.
    """
    from PIL import Image
    from scipy.ndimage import minimum_filter

    path, seed = args
    rng = np.random.default_rng(seed)
    img = np.asarray(Image.open(path).convert("L"))
    img = np.where(img > int(255 * 0.6), 255, 0).astype(np.uint8)  # binarize at 0.6
    k = int(rng.integers(9, 50))  # grow the missing (dark) regions, size 9-49 px
    img = minimum_filter(img, k, mode="constant", cval=255)
    ang = float(rng.uniform(-90, 90))  # rotation, nearest neighbour, fill value 1, same canvas
    img = np.asarray(Image.fromarray(img).rotate(ang, resample=Image.NEAREST, fillcolor=1))
    h, w = img.shape
    y0, x0 = int(rng.integers(0, h - N + 1)), int(rng.integers(0, w - N + 1))  # random crop
    crop = img[y0 : y0 + N, x0 : x0 + N]
    return _finish(crop / 255.0 > 0.6)


def TestMask(path: str) -> np.ndarray:
    """One test mask from a PNG file of an NVIDIA test mask (512 x 512 px, white = missing),
    bit-packed ``(512 * 512 / 8,)`` uint8, True = measured."""
    from PIL import Image

    img = np.asarray(Image.open(path).convert("L"))
    img = np.where(img > int(255 * 0.6), 255, 0)
    return _finish((1 - img / 255.0) > 0.6)


def _pngs(directory: str) -> list[str]:
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".png"))


def BuildMasks(
    root: str,
    out: str,
    n: int = 96000,
    workers: int = 16,
    splits: tuple[str, ...] = ("train", "test"),
) -> list[str]:
    """Build the bit-packed mask libraries.

    Parameters
    ----------
    root : str
        Directory of the extracted NVIDIA Irregular Mask Dataset.
    out : str
        Output directory.
    n : int
        Number of training masks.
    workers : int
        Worker processes.
    splits : tuple of str
        ``'train'`` and / or ``'test'``.

    Returns
    -------
    list of str
        Written files.
    """
    os.makedirs(out, exist_ok=True)
    written = []
    with Pool(workers) as p:
        if "train" in splits:
            src = _pngs(os.path.join(root, TRAIN_DIR))
            rng = np.random.default_rng(MASK_SEED)
            pick = rng.integers(0, len(src), n)
            seeds = rng.integers(0, 2**62, n)
            jobs = [(src[i], int(s)) for i, s in zip(pick, seeds, strict=True)]
            tr = np.stack(p.map(TrainMask, jobs, chunksize=64))
            written.append(os.path.join(out, f"masks_train_{n}.npy"))
            _save_npy(written[-1], tr)
            _summary("train", tr, len(src))
        if "test" in splits:
            te_src = _pngs(os.path.join(root, TEST_DIR))
            te = np.stack(p.map(TestMask, te_src, chunksize=64))
            written.append(os.path.join(out, f"masks_test_{len(te)}.npy"))
            _save_npy(written[-1], te)
            _summary("test", te, len(te_src))
    return written


def _summary(name: str, packed: np.ndarray, n_src: int) -> None:
    v = np.array([np.unpackbits(x, bitorder="little").mean() for x in packed[:2000]])
    print(
        f"{name}: {len(packed)} masks from {n_src} files; measured share mean {v.mean():.3f}"
        f" (all measured {np.mean(v == 1):.3f}, first 2,000)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pm = sub.add_parser("masks", help="mask libraries from the NVIDIA Irregular Mask Dataset")
    pm.add_argument("--irregular-mask-root", required=True, help="extracted dataset directory")
    pm.add_argument("--out", required=True, help="output directory")
    pm.add_argument("--n", type=int, default=96000, help="training masks (default 96000)")
    pm.add_argument("--workers", type=int, default=16)
    pm.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train", "test"])
    for name, n, what in (("valid", 500, "validation"), ("test", 1000, "test")):
        ps = sub.add_parser(name, help=f"{what} set (HDF5)")
        ps.add_argument("--data-root", required=True, help="directory of EMNIST and CIFAR-100")
        ps.add_argument("--mask-root", required=True, help="directory of the mask libraries")
        ps.add_argument("--out", required=True, help="output HDF5 file")
        ps.add_argument("--n", type=int, default=n, help=f"patterns (default {n})")
        ps.add_argument("--device", default="cuda")
        ps.add_argument(
            "--photons",
            nargs=2,
            type=float,
            default=(1e5, 1e7),
            metavar=("LO", "HI"),
            help="photon range over the 512 x 512 grid, log-uniform (default: the paper's 1e5 1e7; "
            "LO = HI gives a fixed count)",
        )
    args = ap.parse_args()
    if hasattr(args, "photons") and not 0 < args.photons[0] <= args.photons[1]:
        ap.error("--photons: 0 < LO <= HI")
    if args.cmd == "masks":
        BuildMasks(args.irregular_mask_root, args.out, args.n, args.workers, tuple(args.splits))
        return
    from k2rnn.data import BuildTestSet, BuildValidationSet
    from k2rnn.diffraction import DiffractionModelV2Config

    build = BuildValidationSet if args.cmd == "valid" else BuildTestSet
    cfg = DiffractionModelV2Config(photons=tuple(args.photons))
    path = build(args.out, args.data_root, args.mask_root, n=args.n, device=args.device, cfg=cfg)
    print(
        f"{args.cmd}: {args.n} patterns, {args.photons[0]:g}-{args.photons[1]:g} photons -> {path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
