"""Training loss of k2rNN and k2rNN-S (Methods, "Training").

The loss combines four terms, all computed after aligning the ground truth with the prediction
for translation and the twin image (``phaseretrieval.AlignObject``):

- an L1 loss on the initial r-space image (the k-space field after the first k-space mixer,
  read out in the 64 x 64 window), weight 0.5;
- an amplitude-weighted cosine loss on the Fourier phases of the k-space field, weight 1.0;
- an L1 loss on its log amplitude, weight 0.1;
- an L1 loss on the refined r-space image (the output), weight 1.0.

Images are compared at the data-consistent scale (`MatchScale`) and normalized by the mean of
the ground truth. The Fourier terms use the far field of the aligned ground truth on the
128 x 128 k-space grid.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import FieldToPeriod, K2rNN, SampledData
from .physics import FFT2C, GRID, KGRID, OBJ, MatchScale, PadObject

WEIGHTS = {"l1_initial": 0.5, "phase": 1.0, "log_amplitude": 0.1, "l1_refined": 1.0}


def _AlignedL1(x: Tensor, gt: Tensor, norm: Tensor) -> Tensor:
    """Mean |x - gt| / mean(gt), with x aligned to gt for translation and the twin image."""
    from phaseretrieval import AlignObject

    return ((AlignObject(x, gt) - gt).abs() / norm).mean()


def InitialImage(out: Tensor, gamma: Tensor, data: Tensor, mask: Tensor) -> Tensor:
    """Initial r-space image ``(N, 1, 64, 64)``: the k-space field after the first k-space mixer,
    inverse Fourier transformed, read out in the object window, rectified and scaled to the
    measured photon count (the same values as ``K2rNN.Readout(FieldToPeriod(...).real)``)."""
    dc, mc = SampledData(data, mask)
    c1 = torch.sqrt(
        (dc * mc).sum(dim=(-2, -1), keepdim=True) / mc.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
    )
    amp = c1 * torch.exp(out[:, 2:3].clamp(-12, 8))
    gamma = gamma * mc
    amp = (amp + gamma * torch.sqrt(dc)) / (1 + gamma)
    phasor = torch.complex(out[:, 0:1], out[:, 1:2])
    field = amp * phasor / phasor.abs().clamp(min=1e-6)
    x = torch.fft.ifft2(torch.fft.ifftshift(field, dim=(-2, -1))).real
    s = (GRID // 2 - OBJ // 2) % KGRID  # start of the object window, modulo the 128 period
    x = torch.roll(x, shifts=(-s, -s), dims=(-2, -1))[..., :OBJ, :OBJ]
    return MatchScale(F.relu(x), data, mask)


def FourierLosses(out: Tensor, initial: Tensor, gt: Tensor, data: Tensor, mask: Tensor):
    """Phase and log-amplitude losses of the k-space field.

    Parameters
    ----------
    out : torch.Tensor
        ``(N, 3, 128, 128)``: a, b and ln A predicted by the k-space ViT.
    initial : torch.Tensor
        ``(N, 1, 64, 64)``: the initial r-space image (defines the alignment of the ground truth).
    gt : torch.Tensor
        ``(N, 1, 64, 64)``: the ground truth at the data-consistent scale.
    data, mask : torch.Tensor
        The pattern and its mask, ``(N, 1, 512, 512)``.

    Returns
    -------
    phase, log_amplitude : torch.Tensor
        Scalars. The phase loss is the mean over the k-space grid of
        ``w |u - u_gt|^2 = 2 w (1 - cos(phi - phi_gt))`` with the unit phasors u = (a, b)/|(a, b)|
        and ``w = sqrt(|F_gt| / mean |F_gt|)``; the log-amplitude loss is the mean of
        ``|ln A - ln(|F_gt| / c1 + 1e-3)|`` with c1 the square root of the mean sampled
        intensity over the measured pixels.
    """
    from phaseretrieval import AlignObject

    with torch.no_grad():
        gt_aligned = AlignObject(gt, initial.detach().clamp(min=0) + 1e-12)
        fg = FFT2C(PadObject(gt_aligned))[..., ::4, ::4]
        u_gt = torch.cat([fg.real, fg.imag], 1) / fg.abs().clamp(min=1e-8)
        w = torch.sqrt(fg.abs() / fg.abs().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12))
        dc, mc = SampledData(data, mask)
        c1 = torch.sqrt(
            (dc * mc).sum(dim=(-2, -1), keepdim=True)
            / mc.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
        )
        log_a_gt = torch.log(fg.abs() / c1 + 1e-3)
    u = out[:, :2] / out[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-6)
    phase = (w * (u - u_gt).square().sum(1, keepdim=True)).mean()
    log_amplitude = (out[:, 2:3].clamp(-12, 8) - log_a_gt).abs().mean()
    return phase, log_amplitude


def TrainingLoss(model: K2rNN, data: Tensor, mask: Tensor, target: Tensor) -> tuple[Tensor, dict]:
    """Total training loss and its terms.

    Parameters
    ----------
    model : K2rNN
        k2rNN or k2rNN-S (a `torch.nn.SyncBatchNorm`-converted model works as well).
    data, mask : torch.Tensor
        Simulated patterns ``(N, 1, 512, 512)`` and masks.
    target : torch.Tensor
        Ground-truth projected phases ``(N, 1, 64, 64)``.

    Returns
    -------
    loss : torch.Tensor
        The weighted sum (`WEIGHTS`).
    logs : dict
        The value of each term.
    """
    out, gamma = model.KSpaceField(data, mask)
    initial = InitialImage(out, gamma, data, mask)
    gt = MatchScale(target, data, mask)
    norm = gt.mean(dim=(-3, -2, -1), keepdim=True).clamp(min=1e-12)
    l1_initial = _AlignedL1(initial, gt, norm)
    phase, log_amplitude = FourierLosses(out, initial, gt, data, mask)
    x = FieldToPeriod(out, gamma, data, mask)
    l1_refined = _AlignedL1(K2rNN.Readout(model.refiner(x, data, mask), data, mask), gt, norm)
    loss = (
        WEIGHTS["l1_initial"] * l1_initial
        + WEIGHTS["phase"] * phase
        + WEIGHTS["log_amplitude"] * log_amplitude
    ) + WEIGHTS["l1_refined"] * l1_refined
    logs = {
        "l1_initial": l1_initial.item(),
        "phase": phase.item(),
        "log_amplitude": log_amplitude.item(),
        "l1_refined": l1_refined.item(),
    }
    return loss, logs
