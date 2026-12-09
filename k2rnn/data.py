"""Data sets of diffraction model V2: the training stream, the validation set and the test set.

- **Training**: patterns generated on the fly on the GPU (`TrainStream`), a new batch at every
  step from the training splits of EMNIST and CIFAR-100 and the training mask library.
- **Validation**: 500 fixed patterns from the first halves of the EMNIST and CIFAR-100 test
  splits and of the test mask library (split ``'valid'``, generator seed 5555).
- **Test**: 1,000 fixed patterns from the second halves (split ``'test'``, generator seed 6000).

The fixed sets are generated in batches of 100 and written to HDF5 files with the datasets
``input`` (masked patterns ``(N, 1, 512, 512)`` float32, photon counts), ``mask``
(``(N, 1, 512, 512)`` bool, True for measured pixels), ``target`` (phase ``(N, 1, 64, 64)``
float32, rad) and one float64 dataset ``(N, k)`` per draw of `k2rnn.diffraction.Simulate`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import h5py
import numpy as np
import torch
from torch import Tensor

from .diffraction import DiffractionModelV2Config, Simulate, SimulationSource
from .physics import GRID, OBJ

__all__ = [
    "BuildSet",
    "BuildTestSet",
    "BuildValidationSet",
    "ReadSet",
    "TEST_SEED",
    "TrainStream",
    "TrainSeed",
    "VALID_SEED",
    "ValidationSet",
]

VALID_SEED = 5555  # generator seed of the validation set
TEST_SEED = 6000  # generator seed of the test set
CHUNK = 100  # patterns per generated batch of the fixed sets
RANK_STRIDE = 7919  # seed offset between the ranks of a multi-GPU training run


def TrainSeed(seed: int, rank: int = 0, start_step: int = 0) -> int:
    """Generator seed of the training stream of one rank.

    Parameters
    ----------
    seed : int
        Seed of the training run.
    rank : int
        Rank of the process in a multi-GPU run (0 for one GPU).
    start_step : int
        Step at which the run (re)starts; 0 for a new run.

    Returns
    -------
    int
        ``seed + start_step + 7919 * rank``.
    """
    return seed + start_step + RANK_STRIDE * rank


class TrainStream:
    """Infinite stream of training batches generated on the fly with diffraction model V2.

    Every rank of a multi-GPU run draws its own batches from its own generator, seeded with
    `TrainSeed`. A single-GPU run resumed from a checkpoint continues the stream exactly when
    the generator state (``stream.generator.get_state()``) is saved and restored with
    ``stream.generator.set_state(...)``.

    Parameters
    ----------
    data_root : str
        Directory of EMNIST and CIFAR-100 (see `k2rnn.diffraction.SimulationSource`).
    mask_root : str
        Directory of the mask libraries.
    device : str or torch.device
        Device of the simulation.
    seed, rank, start_step : int
        See `TrainSeed`.
    cfg : DiffractionModelV2Config, optional
        Probabilities and ranges (default: the paper's).
    src : SimulationSource, optional
        An already loaded ``'train'`` source (``data_root`` and ``mask_root`` are then ignored).

    Attributes
    ----------
    generator : torch.Generator
        Generator of every draw of the stream.
    last_info : dict of str to torch.Tensor or None
        Draws of the last batch (see `k2rnn.diffraction.Simulate`).
    """

    def __init__(
        self,
        data_root: str | None = None,
        mask_root: str | None = None,
        device: str | torch.device = "cuda",
        seed: int = 0,
        rank: int = 0,
        start_step: int = 0,
        cfg: DiffractionModelV2Config | None = None,
        src: SimulationSource | None = None,
    ):
        if src is None:
            if data_root is None or mask_root is None:
                raise ValueError("give data_root and mask_root, or a loaded src")
            src = SimulationSource("train", data_root, mask_root, device)
        self.src = src
        self.cfg = cfg or DiffractionModelV2Config()
        self.generator = torch.Generator(device=src.device).manual_seed(
            TrainSeed(seed, rank, start_step)
        )
        self.last_info: dict[str, Tensor] | None = None

    def Sample(self, batch: int) -> tuple[Tensor, Tensor, Tensor]:
        """Generate one batch.

        Parameters
        ----------
        batch : int
            Number of patterns.

        Returns
        -------
        data : torch.Tensor
            Masked patterns ``(batch, 1, 512, 512)`` float32 in photon counts.
        mask : torch.Tensor
            Boolean ``(batch, 1, 512, 512)``, True for measured pixels.
        target : torch.Tensor
            Phase ``(batch, 1, 64, 64)`` float32, rad.
        """
        data, mask, target, self.last_info = Simulate(batch, self.src, self.cfg, self.generator)
        return data, mask, target

    def Batches(self, batch: int) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        """Endless iterator over `Sample` ``(batch)``."""
        while True:
            yield self.Sample(batch)


def BuildSet(
    path: str,
    split: str,
    n: int,
    seed: int,
    data_root: str | None = None,
    mask_root: str | None = None,
    device: str | torch.device = "cuda",
    cfg: DiffractionModelV2Config | None = None,
    src: SimulationSource | None = None,
) -> str:
    """Generate a fixed set with diffraction model V2 and write it to HDF5.

    The patterns are generated in batches of 100 from one generator seeded with ``seed``; the
    file is written to ``path + '.tmp'`` and renamed when complete.

    Parameters
    ----------
    path : str
        Output HDF5 file.
    split : {'train', 'valid', 'test'}
        Split of the characters, densities and masks.
    n : int
        Number of patterns.
    seed : int
        Generator seed.
    data_root, mask_root : str, optional
        Directories of the sources (see `k2rnn.diffraction.SimulationSource`).
    device : str or torch.device
        Device of the simulation.
    cfg : DiffractionModelV2Config, optional
        Probabilities and ranges (default: the paper's).
    src : SimulationSource, optional
        An already loaded source of ``split`` (``data_root`` and ``mask_root`` are then
        ignored).

    Returns
    -------
    str
        ``path``.
    """
    cfg = cfg or DiffractionModelV2Config()
    if src is None:
        if data_root is None or mask_root is None:
            raise ValueError("give data_root and mask_root, or a loaded src")
        src = SimulationSource(split, data_root, mask_root, device)
    g = torch.Generator(device=src.device).manual_seed(seed)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as out:
        out.create_dataset("input", (n, 1, GRID, GRID), dtype=np.float32)
        out.create_dataset("target", (n, 1, OBJ, OBJ), dtype=np.float32)
        out.create_dataset("mask", (n, 1, GRID, GRID), dtype=np.bool_)
        out.attrs.update(model="diffraction model V2", split=split, seed=seed, config=str(cfg))
        for s in range(0, n, CHUNK):
            x, m, t, info = Simulate(min(CHUNK, n - s), src, cfg, g)
            out["input"][s : s + len(x)] = x.cpu().numpy()
            out["target"][s : s + len(x)] = t.cpu().numpy()
            out["mask"][s : s + len(x)] = m.cpu().numpy()
            for k, v in info.items():
                v = v.detach().double().cpu().numpy().reshape(len(x), -1)
                if k not in out:
                    out.create_dataset(k, (n, v.shape[1]), dtype=np.float64)
                out[k][s : s + len(x)] = v
    os.replace(tmp, path)
    return path


def BuildValidationSet(
    path: str,
    data_root: str | None = None,
    mask_root: str | None = None,
    n: int = 500,
    device: str | torch.device = "cuda",
    src: SimulationSource | None = None,
    cfg: DiffractionModelV2Config | None = None,
) -> str:
    """Generate the validation set (split ``'valid'``, seed 5555) and write it to HDF5.

    See `BuildSet` for the parameters (``cfg``: e.g. another photon range).
    """
    return BuildSet(path, "valid", n, VALID_SEED, data_root, mask_root, device, cfg=cfg, src=src)


def BuildTestSet(
    path: str,
    data_root: str | None = None,
    mask_root: str | None = None,
    n: int = 1000,
    device: str | torch.device = "cuda",
    src: SimulationSource | None = None,
    cfg: DiffractionModelV2Config | None = None,
) -> str:
    """Generate the test set (split ``'test'``, seed 6000) and write it to HDF5.

    See `BuildSet` for the parameters (``cfg``: e.g. another photon range).
    """
    return BuildSet(path, "test", n, TEST_SEED, data_root, mask_root, device, cfg=cfg, src=src)


def ReadSet(
    path: str, index: np.ndarray | slice | None = None, draws: bool = False
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Read patterns of a set written by `BuildSet`.

    Parameters
    ----------
    path : str
        HDF5 file.
    index : numpy.ndarray or slice, optional
        Indices of the patterns (sorted on reading); all by default.
    draws : bool
        Also return the draws.

    Returns
    -------
    data : torch.Tensor
        Masked patterns ``(N, 1, 512, 512)`` float32 in photon counts.
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    target : torch.Tensor
        Phase ``(N, 1, 64, 64)`` float32, rad.
    info : dict of str to torch.Tensor
        Only with ``draws``: every draw, ``(N, k)`` float64.
    """
    if index is None:
        index = slice(None)
    elif not isinstance(index, slice):
        index = np.sort(np.asarray(index))
    with h5py.File(path, "r") as f:
        x = torch.from_numpy(f["input"][index])
        m = torch.from_numpy(f["mask"][index])
        t = torch.from_numpy(f["target"][index])
        if not draws:
            return x, m, t
        info = {k: torch.from_numpy(f[k][index]) for k in f if k not in ("input", "mask", "target")}
    return x, m, t, info


class ValidationSet:
    """The validation set held on a device.

    Parameters
    ----------
    path : str
        HDF5 file written by `BuildValidationSet`.
    device : str or torch.device
        Device of the tensors.
    n : int, optional
        Use the first ``n`` patterns only.

    Attributes
    ----------
    data, mask, target : torch.Tensor
        See `ReadSet`.
    """

    def __init__(self, path: str, device: str | torch.device = "cuda", n: int | None = None):
        x, m, t = ReadSet(path, slice(0, n))
        self.data, self.mask, self.target = x.to(device), m.to(device), t.to(device)

    def __len__(self) -> int:
        return len(self.data)

    def Batches(self, batch: int) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        """Iterate over ``(data, mask, target)`` in order, ``batch`` patterns at a time."""
        for s in range(0, len(self.data), batch):
            yield self.data[s : s + batch], self.mask[s : s + batch], self.target[s : s + batch]
