"""Data-consistency metrics of measured hits (step 6, and the GUI's refinement).

A measured pattern is scored against a reconstruction ``x`` with the run's background template
``b`` as a known background: ``lambda = eta * K_sigma (*) |FT[x]|^2 + b`` (`k2rnn.metrics`), with
the raw counts (before the background subtraction) as Poisson counts. The coherence length sigma
is fitted per pattern by minimizing <D>q (`k2rnn.metrics.FitPartialCoherence`); <RF>q and <D>q
are then evaluated at the fitted sigma.

Unlike `k2rnn.metrics.DataConsistency`, which processes one pattern at a time as for the values in
the paper, these functions process a batch at once (as the workbench always has): batched Fourier
transforms and sums round differently, which moves the fitted sigma within the tolerance of the
fit and changes <RF>q and <D>q by up to about 1e-3 (relative).
"""

from __future__ import annotations

import torch
from torch import Tensor

from k2rnn.metrics import DevianceShells, FitPartialCoherence, ModelIntensity, RFactorShells


@torch.no_grad()
def FitQuality(
    x: Tensor,
    counts: Tensor,
    mask: Tensor,
    background: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """<D>q, <RF>q and the fitted coherence length of a batch of reconstructions.

    Parameters
    ----------
    x : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)`` at any scale (clamped at zero).
    counts : torch.Tensor
        Raw counts ``(N, 1, 512, 512)`` in photons (negative values count as zero).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for valid bins.
    background : torch.Tensor or None
        Known background ``(N, 1, 512, 512)`` in photons (NaN counts as zero), e.g. the run's
        template; None: none.
    dtype : torch.dtype
        Precision of the computation.

    Returns
    -------
    dict of torch.Tensor
        ``"d_q"`` (<D>q), ``"rf_q"`` (<RF>q) and ``"sigma"`` (lag pixels, 0: fully coherent),
        each ``(N,)``.
    """
    sigma = FitPartialCoherence(x, counts, mask, background, dtype)
    lam = ModelIntensity(x, counts, mask, sigma, background, dtype)
    return {
        "d_q": torch.nanmean(DevianceShells(lam, counts, mask), dim=1),
        "rf_q": torch.nanmean(RFactorShells(lam, counts, mask), dim=1),
        "sigma": sigma,
    }


@torch.no_grad()
def RFactorBackground(
    x: Tensor,
    counts: Tensor,
    mask: Tensor,
    background: Tensor | None,
    sigma: Tensor,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """<RF>q of raw counts against ``eta * K_sigma (*) |FT[x]|^2 + background`` at a given sigma.

    Parameters
    ----------
    x : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)``.
    counts : torch.Tensor
        Raw counts ``(N, 1, 512, 512)``.
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``.
    background : torch.Tensor or None
        Known background ``(N, 1, 512, 512)`` (None: none).
    sigma : torch.Tensor
        Coherence lengths ``(N,)`` in lag pixels (``<= 0``: fully coherent).
    dtype : torch.dtype or None
        Precision (default float64).

    Returns
    -------
    torch.Tensor
        ``(N,)``.
    """
    dtype = dtype or torch.float64
    lam = ModelIntensity(x, counts, mask, sigma, background, dtype)
    return torch.nanmean(RFactorShells(lam, counts, mask), dim=1)
