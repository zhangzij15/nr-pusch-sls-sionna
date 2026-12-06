"""Pilot-observation joint PUSCH IRC for a semi-unitary SRS receive beamspace.

Train on the representative PRB and two adjacent PRBs within each half-band.
Fit the central data PRB using noise-adaptive smoothing across the three
local PRBs. Covariance training uses the orthogonal complement of all
four home DM-RS ports on each PRB, including unused home ports.
"""
from functools import lru_cache

import numpy as np
import torch
from sionna.phy.mimo import lmmse_matrix

from .r19_dmrs import DMRS_NOISE_VARIANCE, representative_prbs, type1_pilot_grids


@lru_cache(maxsize=32)
def _training_pilots(widths, num_cells, slot_in_frame, device):
    if min(widths) < 6:
        raise ValueError("Three covariance-training PRBs must fit in each half-band")
    prbs = representative_prbs(widths)[:, None] + np.array([-1, 0, 1])
    pilot = type1_pilot_grids(prbs.ravel(), num_cells, slot_in_frame)
    pilot = pilot.reshape(len(widths), 2, 3, num_cells, 4, 12)
    # Noise in an orthonormal complement has unit variance in each of its
    # eight independent coordinates. The central LS observation is orthogonal
    # to all of them, so its thermal errors do not train its own IRC weights.
    # Keep the two disjoint frequency combs in separate residual strata.
    # Mixing their snapshots hides the heteroscedasticity of a 1/2-layer interferer.
    nullspace = np.zeros((*pilot.shape[:-2],12,8), dtype=np.complex64)
    for comb in (0, 1):
        x = pilot[..., 2*comb:2*comb+2, comb::2]
        q, _ = np.linalg.qr(x.conj().swapaxes(-1,-2).astype(np.complex128), mode="complete")
        nullspace[..., comb::2, 4*comb:4*comb+4] = q[..., 2:]
    return torch.as_tensor(pilot, device=device), torch.as_tensor(nullspace.copy(), device=device)


def covariance_from_snapshots(samples, *, strata=1, return_sample=False):
    """Shrink the beamspace sample covariance toward its scaled identity.

    Shrinkage estimates the sampling variance of traceless sample outer
    products, divided by their squared sample-mean norm. This is the
    finite-sample complex Ledoit-Wolf moment estimate; no true covariance
    or true channel is required. Unit thermal noise sets the loading floor.
    """
    d, n = samples.shape[-2:]
    sample_cov = (samples @ samples.mH) / n
    eye = torch.eye(d, device=samples.device, dtype=samples.dtype)
    scale = sample_cov.diagonal(dim1=-2, dim2=-1).real.mean(-1)
    anisotropy = (sample_cov - scale[..., None, None] * eye).abs().square().sum((-1, -2))
    norms2 = samples.abs().square().sum(-2)
    if strata == 1:
        variance = ((1. - 1./d) * norms2.square().mean(-1) - anisotropy) / (n - 1)
    else:
        # Estimate uncertainty *within* each of the equally weighted combs.
        # A deterministic difference in their mean powers is not sampling noise.
        groups = samples.unflatten(-1,(strata, n//strata)).transpose(-3,-2)
        comb_cov = (groups @ groups.mH) / groups.size(-1)
        comb_mean = comb_cov.diagonal(dim1=-2,dim2=-1).real.mean(-1)
        comb_anisotropy = (comb_cov - comb_mean[...,None,None]*eye).abs().square().sum((-2,-1))
        fourth = norms2.unflatten(-1,(strata, n//strata)).square().mean(-1)
        variance = (((1.-1./d)*fourth - comb_anisotropy).clamp_min(0).mean(-1)
                    / (strata*(groups.size(-1)-1)))
    eps = torch.finfo(scale.dtype).eps
    weight = torch.where(anisotropy > 0, variance / anisotropy.clamp_min(eps**2), 1.).clamp(0., 1.)
    loading = weight * scale.clamp_min(1.) + eps * d * scale.clamp_min(1.)
    # The sample term is PSD, so only blocks with less than one unit
    # of diagonal loading can fall below the known thermal variance.
    needs_floor = loading < 1.
    if needs_floor.any():
        minimum = torch.linalg.eigvalsh(sample_cov[needs_floor].to(torch.complex128))[..., 0]
        required = 1. - (1. - weight[needs_floor]) * minimum
        loading[needs_floor] = torch.maximum(loading[needs_floor], required.to(loading.dtype))
    cov = (1. - weight[..., None, None]) * sample_cov + loading[..., None, None] * eye
    return (cov, weight, sample_cov) if return_sample else (cov, weight)


def estimate_from_pilots(observation, own_pilots, nullspace, active, *, return_sample=False):
    """Fit the home channel and external covariance from received pilots only.

    Shapes are [..., 3 PRBs, d, 12 RE], [..., 3, 4 ports, 12],
    [..., 3, 12, 8 residual dimensions], and [..., 4 ports].
    """
    # [PRB,beam,comb,residual] -> [beam,comb*PRB*residual].
    projected = (observation @ nullspace).unflatten(-1,(2,4))
    residual = projected.movedim(-4,-2).flatten(-3)
    per_prb = (observation @ own_pilots.mH) * DMRS_NOISE_VARIANCE
    left, center, right = per_prb.unbind(-3)
    curvature = center - .5*(left + right)
    # The centre-minus-neighbours LS contrast has 3/2 times the noise
    # power of one PRB. Estimate it from the matching comb's nullspace;
    # only smooth the noise fraction of the observed contrast. The flat
    # case pools all three equally; coherent curvature is retained.
    projected_power = projected.abs().square().sum(-3).mean((-3,-1))
    noise = (1.5 * DMRS_NOISE_VARIANCE * projected_power).repeat_interleave(2, dim=-1)
    contrast = curvature.abs().square().sum(-2)
    smooth = (noise / contrast.clamp_min(torch.finfo(contrast.dtype).tiny)).clamp(max=1.)
    ls = (center - (2./3.) * smooth.unsqueeze(-2) * curvature) * active.unsqueeze(-2)
    return (ls, *covariance_from_snapshots(residual, strata=2, return_sample=return_sample))


def joint_weights(channel_estimate, covariance):
    """One multiuser MMSE combiner for all local layers in the receive basis."""
    # Keep double precision through the factorization to retain the noise
    # floor for nearly collinear layers. The stored weights act via Wᴴ.
    return lmmse_matrix(channel_estimate, covariance, precision="double").mH.to(channel_estimate.dtype)


def data_sinr(weights, local, external, gain_estimate=None, modulation_order=2, *, covariance_estimate=None):
    """Score the physical samples with the gain and disturbance assumed by the demapper."""
    transfer = weights.mH @ local
    own = transfer.diagonal(dim1=-2,dim2=-1)
    local_power = transfer.abs().square()
    local_power.diagonal(dim1=-2,dim2=-1).zero_()
    thermal = weights.abs().square().sum(-2)
    outside = thermal + (weights.mH @ external).abs().square().sum(-1)
    interference = outside + local_power.sum(-1)
    if gain_estimate is None and covariance_estimate is None:
        std = torch.where(interference > 0, interference, 1.).sqrt()
        return (own.abs() / std).square()
    estimated_transfer = transfer if gain_estimate is None else weights.mH @ gain_estimate
    assumed = estimated_transfer.diagonal(dim1=-2, dim2=-1)
    estimated_leakage = estimated_transfer.abs().square()
    estimated_leakage.diagonal(dim1=-2, dim2=-1).zero_()
    # MU ICE and RCE both learn external interference plus noise from pilots.
    # The separate full-array SU reference assumes a known external covariance.
    measured_outside = (outside if covariance_estimate is None else
                        (weights.conj() * (covariance_estimate @ weights)).sum(-2).real.clamp_min(0.))
    metric_variance = measured_outside + estimated_leakage.sum(-1)
    from .r19_soft_qam import soft_decision_sinr
    return soft_decision_sinr(own, assumed, interference, modulation_order, metric_variance=metric_variance)


@torch.inference_mode()
def mu_pusch_sinr(local, external, local_active, bands, cells, *, band_prbs,
                  slot, seed, dmrs_csi, num_cells, modulation_order=2, external_timing_s=None, pilot_local=None, pilot_external=None,
                  pilot_observation=None, physical_ports=None,
                  return_diagnostics=False, covariance_observer=None, secondary_data=None, additional_data=None):
    """Synthesize received pilots, train joint IRC, then measure actual SINR.

    local [V,2,d,4], external [V,2,d,4*num_cells] are true effective data
    channels in the supplied semi-unitary receive basis, in thermal-noise
    units. Pack up to two home UEs on disjoint port subsets within 0..3;
    pad unused ports with zero. External is indexed by sector*4+port; padding
    and all serving-sector columns must be zero. local_active [V,4] masks
    unused ports. bands and cells are [V]. ICE uses ideal home CSI only.
    pilot_observation [V,2,3,d,12] supplies the noiseless, exact per-RE DMRS
    samples. Controlled tests can omit it and supply PRB-flat channels via
    pilot_local and pilot_external. Omitting all three uses the data channels.
    additional_data supplies later samples with the same layout as local and
    external. Both operational and matched-diagnostic SINRs preserve each
    supplied data sample. Pilot covariance diagnostics use the primary sample.
    """
    if dmrs_csi not in ("ice", "rce"):
        raise ValueError("dmrs_csi must be 'ice' or 'rce'")
    device, dtype = local.device, local.dtype
    widths = tuple(int(b) for b in band_prbs)
    bands = torch.as_tensor(bands, dtype=torch.long, device=device)
    cells = torch.as_tensor(cells, dtype=torch.long, device=device)
    active = torch.as_tensor(local_active, dtype=torch.bool, device=device)[:, None, :]
    d = local.shape[-2]
    grids, complements = _training_pilots(widths, num_cells, int(slot) % 20, device)
    own = grids[bands, :, :, cells].to(dtype)
    nullspace = complements[bands, :, :, cells].to(dtype)
    if pilot_observation is None:
        tx_pilots = grids[bands].to(dtype).flatten(-3, -2)
        if (pilot_local is None) != (pilot_external is None):
            raise ValueError("Supply both three-PRB training channels together")
        if pilot_local is None:
            pilot_local = local.unsqueeze(-3)
            pilot_external = external.unsqueeze(-3)
        elif (pilot_local.shape != local.shape[:-2] + (3,) + local.shape[-2:]
              or pilot_external.shape != external.shape[:-2] + (3,) + external.shape[-2:]):
            raise ValueError("Training channels must include three aligned PRBs per frequency sample")
        if external_timing_s is not None:
            delay = torch.as_tensor(external_timing_s, device=device, dtype=local.real.dtype)
            if delay.shape != (len(cells), external.size(-1)):
                raise ValueError("Provide one serving-referenced delay per victim and foreign port")
            offset_hz = 30000. * (torch.arange(12, device=device, dtype=local.real.dtype) - 5.5)
            phase = -2*torch.pi * delay[:, None, None, :, None] * offset_hz
            tx_pilots = tx_pilots * torch.polar(torch.ones_like(phase), phase)
        y = pilot_external @ tx_pilots + pilot_local @ own
    else:
        if pilot_local is not None or pilot_external is not None or external_timing_s is not None:
            raise ValueError("Supply either the pilot observations or the PRB-center channels")
        if pilot_observation.shape != (*local.shape[:-2], 3, d, 12):
            raise ValueError("Provide 12 observed pilot samples per training PRB and beam")
        y = pilot_observation
    generator = torch.Generator(device=device).manual_seed(
        ((int(seed) ^ 0x44524D55) + int(slot) * 0x9E3779B97F4A7C15) % (1 << 63))
    # Draw once by absolute DFT port so permuting or changing the selected
    # beams preserves common thermal samples on all overlapping directions.
    port_count = d if physical_ports is None else 256
    noise = torch.randn((len(widths),num_cells,2,3,port_count,12), device=device,
                        dtype=dtype, generator=generator)
    if physical_ports is None:
        noise = noise[bands,cells]
    else:
        ports = torch.as_tensor(physical_ports,device=device,dtype=torch.long)
        noise = noise[bands[:,None],cells[:,None],:,:,ports].permute(0,2,3,1,4)
    estimated, cov, shrinkage, raw_cov = estimate_from_pilots(y+noise, own, nullspace, active,
                                                               return_sample=True)
    selected = local if dmrs_csi == "ice" else estimated
    weights = joint_weights(selected, cov)
    primary = data_sinr(weights, local, external, estimated if dmrs_csi=="rce" else None,
                        modulation_order, covariance_estimate=cov) * active
    sinr = primary
    if secondary_data is not None:
        groups, local2, external2, ports2 = secondary_data
        # RCE retains the very same filter learned from DMRS. ICE has
        # instantaneous local CSI on this RE, and the same measured Ruu.
        if dmrs_csi == "rce":
            w2, gain2 = weights[groups], estimated[groups]
        else:
            w2, gain2 = joint_weights(local2, cov[groups]), None
        q = torch.broadcast_to(torch.as_tensor(modulation_order, device=device), primary.shape)
        alternate = data_sinr(w2, local2, external2, gain2, q[groups], covariance_estimate=cov[groups])
        sinr = primary.clone()
        sinr[groups] = torch.where(ports2, alternate, primary[groups])
    if covariance_observer is not None:
        covariance_observer(raw_cov)
    result = sinr
    later_alternate = []
    if additional_data is not None:
        gain = estimated if dmrs_csi == "rce" else None
        samples = [sinr]
        for local_next, external_next in additional_data:
            next_weights = weights if dmrs_csi == "rce" else joint_weights(local_next, cov)
            samples.append(data_sinr(next_weights, local_next, external_next, gain, modulation_order,
                                     covariance_estimate=cov) * active)
            if return_diagnostics:
                alt = estimated if dmrs_csi == "ice" else local_next
                alt_gain = estimated if dmrs_csi == "ice" else None
                later_alternate.append(data_sinr(joint_weights(alt, cov), local_next, external_next, alt_gain,
                                                 modulation_order, covariance_estimate=cov) * active)
        result = torch.stack(samples, dim=-1)
    if not return_diagnostics:
        return result
    # True covariance is constructed only after the receiver output is fixed.
    ref = external @ external.mH + torch.eye(d, device=device, dtype=dtype)
    def nmse(observed, reference):
        energy = reference.abs().square().sum((-1, -2))
        error = (observed - reference).abs().square().sum((-1, -2))
        return torch.where(energy > 0, error / energy.clamp_min(torch.finfo(energy.dtype).tiny), 0.)
    # Compare channel estimates at the exact same grant, CSI age, pilot
    # noise, measured covariance, transmit power, ranks and data channels.
    alt = estimated if dmrs_csi == "ice" else local
    alt_sinr = data_sinr(joint_weights(alt,cov), local, external, alt if dmrs_csi=="ice" else None,
                         modulation_order, covariance_estimate=cov) * active
    if secondary_data is not None:
        alternate_estimate = estimated[groups] if dmrs_csi == "ice" else local2
        alternate_gain = alternate_estimate if dmrs_csi == "ice" else None
        control = data_sinr(joint_weights(alternate_estimate, cov[groups]), local2, external2,
                            alternate_gain, q[groups], covariance_estimate=cov[groups])
        alt_sinr[groups] = torch.where(ports2, control, alt_sinr[groups])
    if additional_data is not None:
        alt_sinr = torch.stack([alt_sinr, *later_alternate], dim=-1)
    ice, rce = (result, alt_sinr) if dmrs_csi == "ice" else (alt_sinr, result)
    return result, dict(covariance_nmse=nmse(cov, ref), shrinkage=shrinkage,
                      ls_nmse=nmse(estimated, local), covariance_snapshots=24,
                      matched_ice_sinr=ice, matched_rce_sinr=rce)
