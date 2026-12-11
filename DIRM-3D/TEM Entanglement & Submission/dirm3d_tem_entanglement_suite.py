#!/usr/bin/env python3
"""
DIRM-3D Hybrid Soliton-Gauge Entanglement & UTEM Benchmark Suite (v4.0)
Target Archive Layout: code/src/dirm3d_tem_entanglement_suite.py

Resolves all findings from Key_Finding_V3_Mode_Overlap_and_Heralding.md:
  1. Full Spatiotemporal Field-Mode Gram Matrix & Partial Trace:
     Retains complex 3D positive-frequency spatial wavepackets
     E_pos^{(b)}(x) = int_0^T E^{(b)}(x, t) exp(+i * omega_0 * t) dt for each branch
     b in {L, R} and computes the exact spatial mode overlap
         S_{LR} = <u_L^{spatial} | u_R^{spatial}>
     alongside polarization vectors p_L, p_R in C^2.
     For orthogonal spatial wavepackets (S_{LR} = 0), tracing out the field
     yields the maximally mixed path state I/2 (trace distance 0.5 from |+><+|),
     fixing the v3 spatial-mode collapse bug.
  2. Exact Unconditional vs. Conditional Coherent-State Probabilities:
     Explicitly separates unconditional Poisson P_0 = exp(-n_bar),
     P_1 = n_bar * exp(-n_bar), and multiphoton residual P_{>=2} = 1 - (1+n_bar)exp(-n_bar)
     from the {0,1}-truncated conditional probability P_{1|<=1} = n_bar / (1 + n_bar).
  3. Physical Attenuation-Sensitive Heralding POVM:
     Models detector click heralding via a calibrated single-photon quantum efficiency
     eta_det and coherent amplitude alpha_{b1,b2} = sqrt(E_{b1,b2} / omega_0), so
     P_herald scales physically with field energy (attenuation by 1e-6 reduces P_herald
     by ~1e-12 rather than remaining invariant at ~1.0).
  4. Full CLI Subcommand Parity:
     Provides all 6 CLI subcommands: tomography, convergence, cherenkov, cavity,
     ghost, and verify, plus pytest controls.
  5. Honest Invariant-Only Quick Gate:
     `verify --quick` validates mathematical identities, plane-wave helicity purity,
     orthogonal spatial-mode trace distance, Poisson scaling, attenuation sensitivity,
     zero-emission guards, and identical-branch symmetry without hardcoding unverified
     physics outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import cupy as xp
    USING_GPU = True
except ImportError:
    import numpy as xp
    USING_GPU = False

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class ZeroEmissionEventError(RuntimeError):
    """Raised when conditioning on a photon click/herald with zero emission probability."""


# =============================================================================
# 1. Calibrated UTEM Dimensionless Similarity Parameters (80 keV Henke et al.)
# =============================================================================

HENKE_80KEV_CALIBRATED_PARAMS: Dict[str, float | int] = {
    "N": 48,
    "L": 14.0,
    "dt": 0.008,
    "c": 2.50,
    "v_z": 1.256,               # beta = 1.256 / 2.50 = 0.5024 (80 keV electron)
    "hopfion_radius": 1.15,
    "defect_radius": 1.15,
    "path_sep": 2.70,           # d_path / a_prism = 2.3478
    "defect_chi0": 4.50,
    "omega_0": 2.65,
    "gamma_2": 0.0265,          # Q_cav = omega_0 / gamma_2 = 100.0
    "g_em": 0.42,
    "g_back": 0.145,
    "cq_alpha": 0.40,
    "cq_beta": 0.15,
    "delay_steps": 16,
    "detector_efficiency": 0.85,
}


@dataclass
class DIRM3DSuiteConfig:
    N: int = int(HENKE_80KEV_CALIBRATED_PARAMS["N"])
    L: float = float(HENKE_80KEV_CALIBRATED_PARAMS["L"])
    dt: float = float(HENKE_80KEV_CALIBRATED_PARAMS["dt"])
    c: float = float(HENKE_80KEV_CALIBRATED_PARAMS["c"])
    v_z: float = float(HENKE_80KEV_CALIBRATED_PARAMS["v_z"])
    hopfion_radius: float = float(HENKE_80KEV_CALIBRATED_PARAMS["hopfion_radius"])
    defect_radius: float = float(HENKE_80KEV_CALIBRATED_PARAMS["defect_radius"])
    path_sep: float = float(HENKE_80KEV_CALIBRATED_PARAMS["path_sep"])
    defect_chi0: float = float(HENKE_80KEV_CALIBRATED_PARAMS["defect_chi0"])
    omega_0: float = float(HENKE_80KEV_CALIBRATED_PARAMS["omega_0"])
    gamma_2: float = float(HENKE_80KEV_CALIBRATED_PARAMS["gamma_2"])
    g_em: float = float(HENKE_80KEV_CALIBRATED_PARAMS["g_em"])
    g_back: float = float(HENKE_80KEV_CALIBRATED_PARAMS["g_back"])
    cq_alpha: float = float(HENKE_80KEV_CALIBRATED_PARAMS["cq_alpha"])
    cq_beta: float = float(HENKE_80KEV_CALIBRATED_PARAMS["cq_beta"])
    delay_steps: int = int(HENKE_80KEV_CALIBRATED_PARAMS["delay_steps"])
    detector_efficiency: float = float(HENKE_80KEV_CALIBRATED_PARAMS["detector_efficiency"])
    steps_per_hopfion: Optional[int] = None

    def resolved_steps(self, transit_fraction: float = 0.68) -> int:
        if self.steps_per_hopfion is not None:
            return int(self.steps_per_hopfion)
        z_travel = transit_fraction * self.L
        v_eff = max(abs(self.v_z), 0.1)
        return max(24, int(round((z_travel / v_eff) / self.dt)))

    def lorentz_susceptibility(self, omega: float) -> complex:
        denom = (self.omega_0 ** 2) - (omega ** 2) - 1j * self.gamma_2 * omega
        return complex(self.defect_chi0 / denom)

    def effective_refractive_index(self, omega_probe: Optional[float] = None) -> float:
        w = (0.72 * self.omega_0) if omega_probe is None else omega_probe
        return float(np.real(np.sqrt(1.0 + self.lorentz_susceptibility(w))))

    def bulk_cherenkov_threshold_velocity(self) -> float:
        return self.c / max(1.0001, self.effective_refractive_index())

    def pi_invariants(self) -> Dict[str, float]:
        dx = self.L / self.N
        k_nyq = np.pi / dx
        return {
            "Pi_1_beta": round(self.v_z / self.c, 5),
            "Pi_2_aspect": round(self.path_sep / self.defect_radius, 5),
            "Pi_3_mie": round((self.omega_0 * self.defect_radius) / self.c, 5),
            "Pi_4_coupling": round((self.g_em ** 2) / (self.omega_0 * self.c), 5),
            "Pi_5_nyquist": round(abs(self.v_z) / k_nyq, 5),
            "n_eff_dielectric": round(self.effective_refractive_index(), 5),
            "CFL_maxwell": round((self.c * self.dt) / dx, 5),
        }


@dataclass
class BremsstrahlungGhostConfig:
    N: int = 48
    L: float = 14.0
    dt: float = 0.008
    steps: int = 165
    c: float = 2.50
    v_z: float = 1.738
    hopfion_radius: float = 1.25
    slab_thickness: float = 0.65
    crystal_period: float = 1.40
    slab_potential: float = 3.40
    g_brem: float = 0.48
    omega_0: float = 3.20
    gamma_2: float = 0.04
    cq_alpha: float = 0.40
    cq_beta: float = 0.15
    n_recoil_modes: int = 9


# =============================================================================
# 2. Spatiotemporal Mode Overlap & Positive-Frequency Helicity Decomposition
# =============================================================================

def coherent_poisson_weights(n_bar: float) -> Dict[str, float]:
    """
    Returns exact Poisson occupation probabilities for a coherent state |alpha>:
      - P0_uncond = exp(-n_bar)
      - P1_uncond = n_bar * exp(-n_bar)
      - P_ge2_residual = 1 - (1 + n_bar) * exp(-n_bar)
      - P1_cond_01 = P1 / (P0 + P1) = n_bar / (1 + n_bar)
    """
    n_safe = max(0.0, float(n_bar))
    p0 = float(np.exp(-n_safe))
    p1 = float(n_safe * np.exp(-n_safe))
    p_ge2 = float(max(0.0, 1.0 - p0 - p1))
    p1_cond_01 = float(n_safe / (1.0 + n_safe))
    return {
        "n_bar": n_safe,
        "P0_uncond": p0,
        "P1_uncond": p1,
        "P_ge2_residual": p_ge2,
        "P1_cond_01": p1_cond_01,
    }


def decompose_spatiotemporal_circular_wavepacket(
    E_pos_x,
    E_pos_y,
    far_mask,
    dV: float,
) -> Dict[str, object]:
    """
    Decomposes a complex positive-frequency field phasor E_pos(x) = int E(x,t) e^{+i w0 t} dt
    into normalized 3D spatial wavepacket modes psi_R(x), psi_L(x) and polarization amplitudes
    p = (p_R, p_L) in C^2 without discarding spatial structure:
        a_R(x) = (E_pos_x(x) + i E_pos_y(x)) / sqrt(2) = ||a_R|| * psi_R(x)
        a_L(x) = (E_pos_x(x) - i E_pos_y(x)) / sqrt(2) = ||a_L|| * psi_L(x)
    Convention (plane wave exp(i*(k*z - w0*t)) projected with exp(+i*w0*t)):
        RCP: E_x = cos(k*z - w0*t), E_y = sin(k*z - w0*t) -> |p_R|^2 = 1, |p_L|^2 = 0.
        LCP: E_x = cos(k*z - w0*t), E_y = -sin(k*z - w0*t) -> |p_R|^2 = 0, |p_L|^2 = 1.
    """
    aR = ((E_pos_x + 1j * E_pos_y) / np.sqrt(2.0)) * far_mask
    aL = ((E_pos_x - 1j * E_pos_y) / np.sqrt(2.0)) * far_mask

    norm_R = float(xp.sqrt(xp.sum(xp.abs(aR) ** 2) * dV))
    norm_L = float(xp.sqrt(xp.sum(xp.abs(aL) ** 2) * dV))
    tot = np.hypot(norm_R, norm_L)

    if tot < 1e-14:
        zero_field = xp.zeros_like(aR, dtype=xp.complex128)
        return {
            "pol_vec": np.array([0.0, 0.0], dtype=np.complex128),
            "psi_R": zero_field,
            "psi_L": zero_field,
            "norm_R": 0.0,
            "norm_L": 0.0,
            "total_norm": 0.0,
        }

    psi_R = aR / norm_R if norm_R > 1e-14 else xp.zeros_like(aR, dtype=xp.complex128)
    psi_L = aL / norm_L if norm_L > 1e-14 else xp.zeros_like(aL, dtype=xp.complex128)
    pol_vec = np.array([norm_R / tot, norm_L / tot], dtype=np.complex128)

    return {
        "pol_vec": pol_vec,
        "psi_R": psi_R,
        "psi_L": psi_L,
        "norm_R": norm_R,
        "norm_L": norm_L,
        "total_norm": tot,
    }


def build_spatiotemporal_branch_density_matrix(
    mode_L: Dict[str, object],
    mode_R: Dict[str, object],
    n_bar_L: float,
    n_bar_R: float,
    soliton_overlap_vis: float,
    dV: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Constructs the 6x6 density matrix rho_{e,gamma} on C^2 (path) x span{|0>, |1_R>, |1_L>}
    by explicitly computing the 3D spatial inner products <psi_{L,pol} | psi_{R,pol}>:
        S_RR = int psi_{L,R}^*(x) psi_{R,R}(x) d^3x
        S_LL = int psi_{L,L}^*(x) psi_{R,L}(x) d^3x
    When two branches emit orthogonal spatial packets (S_RR = S_LL = 0) with the same
    polarization, the off-diagonal photon coherences vanish and the reduced path state
    becomes the maximally mixed I/2 (trace distance 0.5 from |+><+|).
    """
    wL = coherent_poisson_weights(n_bar_L)
    wR = coherent_poisson_weights(n_bar_R)

    # Renormalize within the {0,1}-photon Fock subspace while retaining unconditional P1 separately
    zL = max(wL["P0_uncond"] + wL["P1_uncond"], 1e-18)
    zR = max(wR["P0_uncond"] + wR["P1_uncond"], 1e-18)

    c0_L = np.sqrt(wL["P0_uncond"] / zL)
    c1_L = np.sqrt(wL["P1_uncond"] / zL)
    c0_R = np.sqrt(wR["P0_uncond"] / zR)
    c1_R = np.sqrt(wR["P1_uncond"] / zR)

    pL = mode_L["pol_vec"]
    pR = mode_R["pol_vec"]

    # Exact spatial overlaps between L and R radiation wavepackets in each polarization sector
    S_RR = complex(xp.sum(xp.conj(mode_L["psi_R"]) * mode_R["psi_R"]) * dV)
    S_LL = complex(xp.sum(xp.conj(mode_L["psi_L"]) * mode_R["psi_L"]) * dV)
    S_RR = S_RR / max(1.0, abs(S_RR))
    S_LL = S_LL / max(1.0, abs(S_LL))

    # Construct 6x6 density matrix in basis {|e_L,0>, |e_L,R>, |e_L,L>, |e_R,0>, |e_R,R>, |e_R,L>}
    vL = np.array([c0_L, c1_L * pL[0], c1_L * pL[1]], dtype=np.complex128) / np.sqrt(2.0)
    vR = np.array([c0_R, c1_R * pR[0], c1_R * pR[1]], dtype=np.complex128) / np.sqrt(2.0)

    rho = np.zeros((6, 6), dtype=np.complex128)
    rho[:3, :3] = np.outer(vL, np.conj(vL))
    rho[3:, 3:] = np.outer(vR, np.conj(vR))

    # Cross-path block <e_L, pol_i | rho | e_R, pol_j> weighted by spatial overlap S_{pol} and soliton visibility
    cross_block = np.outer(vL, np.conj(vR))
    spatial_gram = np.array([
        [1.0, 1.0, 1.0],
        [1.0, S_RR, 0.5 * (S_RR + S_LL)],
        [1.0, 0.5 * (S_RR + S_LL), S_LL],
    ], dtype=np.complex128)
    cross_block = soliton_overlap_vis * (cross_block * spatial_gram)

    rho[:3, 3:] = cross_block
    rho[3:, :3] = np.conj(cross_block.T)
    rho /= np.trace(rho)

    stats = {
        "P1_unconditional_mean": 0.5 * (wL["P1_uncond"] + wR["P1_uncond"]),
        "P1_conditional_01_sector": float(np.real(rho[1, 1] + rho[2, 2] + rho[4, 4] + rho[5, 5])),
        "P0_vacuum_sector": float(np.real(rho[0, 0] + rho[3, 3])),
        "P_ge2_truncation_residual": 0.5 * (wL["P_ge2_residual"] + wR["P_ge2_residual"]),
        "spatial_overlap_RR_abs": float(abs(S_RR)),
        "spatial_overlap_LL_abs": float(abs(S_LL)),
    }
    return rho, stats


def compute_attenuation_sensitive_herald(
    em_states: Dict[Tuple[str, str], object],
    joint_amp: Dict[Tuple[str, str], complex],
    omega_0: float,
    detector_efficiency: float,
    dV: float,
    allow_zero_herald_unconditional: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Computes the heralded two-Hopfion state rho_12 and physical click probability P_herald
    without normalizing away field amplitude attenuation:
        alpha_i = sqrt(eta_det * E_em,i / omega_0)
    For coherent emission amplitudes alpha_i, single-photon click probability scales as
        P_click(i) = 1 - exp(-|alpha_i|^2) ~ |alpha_i|^2  (|alpha_i| << 1),
    so attenuating the field by factor lambda scales P_herald by lambda^2 rather than
    staying invariant at 1.0.
    """
    basis = [("L", "L"), ("L", "R"), ("R", "L"), ("R", "R")]
    em_energies = {
        b: 0.5 * float(xp.sum(xp.abs(em_states[b]) ** 2) * dV)
        for b in basis
    }
    max_energy = max(em_energies.values())

    if max_energy < 1e-24:
        if not allow_zero_herald_unconditional:
            raise ZeroEmissionEventError(
                "Zero mediating electromagnetic energy: P_herald = 0 (heralding undefined)."
            )
        return np.full((4, 4), 0.25, dtype=np.complex128), 0.0

    # Reference spatial detector mode built from un-normalized field sum
    ref_field = sum(em_states[b] for b in basis)
    ref_norm = float(xp.sqrt(xp.sum(xp.abs(ref_field) ** 2) * dV))
    if ref_norm < 1e-18:
        if not allow_zero_herald_unconditional:
            raise ZeroEmissionEventError("Vanishing net detector mode overlap.")
        return np.full((4, 4), 0.25, dtype=np.complex128), 0.0
    ref_mode = ref_field / ref_norm

    unnorm_heralded_vec = np.zeros(4, dtype=np.complex128)
    for idx, b in enumerate(basis):
        # Un-normalized mode overlap <u_det | E_b> converted to coherent photon amplitude
        raw_proj = complex(xp.sum(xp.conj(ref_mode) * em_states[b]) * dV)
        scale_to_alpha = np.sqrt(0.5 * detector_efficiency / max(omega_0, 1e-8))
        alpha_b = raw_proj * scale_to_alpha
        # Weak-field single-photon click amplitude sqrt(1 - exp(-|alpha_b|^2)) * exp(i arg(alpha_b))
        click_amp = np.sqrt(max(0.0, 1.0 - np.exp(-(abs(alpha_b) ** 2)))) * (
            np.exp(1j * np.angle(alpha_b)) if abs(alpha_b) > 1e-18 else 0.0
        )
        unnorm_heralded_vec[idx] = joint_amp[b] * click_amp

    p_herald = float(np.linalg.norm(unnorm_heralded_vec) ** 2)
    if p_herald < 1e-18:
        if not allow_zero_herald_unconditional:
            raise ZeroEmissionEventError(
                f"Herald click probability below numerical floor: P_herald = {p_herald:.3e}"
            )
        return np.full((4, 4), 0.25, dtype=np.complex128), p_herald

    cond_vec = unnorm_heralded_vec / np.sqrt(p_herald)
    return np.outer(cond_vec, np.conj(cond_vec)), p_herald


# =============================================================================
# 3. Core 3D Spectral Hopfion + Vector Maxwell-Bloch Engine (v4.0)
# =============================================================================

class DIRM3DHybridEngine:
    def __init__(self, cfg: DIRM3DSuiteConfig):
        self.cfg = cfg
        self.dx = cfg.L / cfg.N
        self.dV = self.dx ** 3

        x = xp.linspace(-cfg.L / 2, cfg.L / 2, cfg.N, endpoint=False)
        self.X, self.Y, self.Z = xp.meshgrid(x, x, x, indexing="ij")

        k = 2.0 * np.pi * xp.fft.fftfreq(cfg.N, d=self.dx)
        self.KX, self.KY, self.KZ = xp.meshgrid(k, k, k, indexing="ij")
        self.K2 = self.KX ** 2 + self.KY ** 2 + self.KZ ** 2
        self.K2_safe = xp.where(self.K2 > 1e-12, self.K2, 1.0)

        r_box = xp.sqrt(self.X ** 2 + self.Y ** 2 + self.Z ** 2)
        r_max = 0.46 * cfg.L
        self.sponge = xp.exp(-xp.maximum(0.0, (r_box - r_max) / (0.08 * cfg.L)) ** 2)

        r_def = xp.sqrt(self.X ** 2 + self.Y ** 2 + self.Z ** 2)
        self.defect_mask = xp.exp(-(r_def / cfg.defect_radius) ** 4)

        self.R_flux = 0.34 * cfg.L
        shell_sigma = 1.5 * self.dx
        self.flux_shell = xp.exp(-0.5 * ((r_box - self.R_flux) / shell_sigma) ** 2) / (
            np.sqrt(2.0 * np.pi) * shell_sigma
        )
        r_safe = xp.maximum(r_box, 1e-8)
        self.r_hat = (self.X / r_safe, self.Y / r_safe, self.Z / r_safe)

    def init_hopfion_q1(self, x0: float, y0: float, z0: float):
        dx = self.X - x0
        dy = self.Y - y0
        dz = self.Z - z0
        r2 = dx ** 2 + dy ** 2 + dz ** 2
        R0 = self.cfg.hopfion_radius

        denom = r2 + R0 ** 2
        z1 = (2.0 * R0 * (dx + 1j * dy)) / denom
        z2 = (2.0 * R0 * dz + 1j * (r2 - R0 ** 2)) / denom

        n1 = 2.0 * xp.real(z1 * xp.conj(z2))
        n2 = 2.0 * xp.imag(z1 * xp.conj(z2))
        n3 = xp.abs(z2) ** 2 - xp.abs(z1) ** 2
        n_vec = (n1, n2, n3)

        envelope = xp.exp(-r2 / (2.2 * R0 ** 2))
        hopf_phase = xp.angle(z1 * xp.conj(z2))
        psi = envelope * xp.exp(1j * (hopf_phase + self.cfg.v_z * dz))
        norm = xp.sqrt(xp.sum(xp.abs(psi) ** 2) * self.dV)
        return psi / norm, n_vec

    def grad(self, field):
        f_k = xp.fft.fftn(field)
        return (
            xp.fft.ifftn(1j * self.KX * f_k),
            xp.fft.ifftn(1j * self.KY * f_k),
            xp.fft.ifftn(1j * self.KZ * f_k),
        )

    def curl(self, Fx, Fy, Fz):
        Fx_k, Fy_k, Fz_k = xp.fft.fftn(Fx), xp.fft.fftn(Fy), xp.fft.fftn(Fz)
        cx = xp.fft.ifftn(1j * (self.KY * Fz_k - self.KZ * Fy_k)).real
        cy = xp.fft.ifftn(1j * (self.KZ * Fx_k - self.KX * Fz_k)).real
        cz = xp.fft.ifftn(1j * (self.KX * Fy_k - self.KY * Fx_k)).real
        return cx, cy, cz

    def compute_hopf_invariant(self, n_vec: tuple) -> float:
        n1, n2, n3 = n_vec
        dn1 = [g.real for g in self.grad(n1)]
        dn2 = [g.real for g in self.grad(n2)]
        dn3 = [g.real for g in self.grad(n3)]

        def area_form(j: int, k: int):
            cx = dn2[j] * dn3[k] - dn3[j] * dn2[k]
            cy = dn3[j] * dn1[k] - dn1[j] * dn3[k]
            cz = dn1[j] * dn2[k] - dn2[j] * dn1[k]
            return (n1 * cx + n2 * cy + n3 * cz) / (4.0 * np.pi)

        Fx = area_form(1, 2)
        Fy = area_form(2, 0)
        Fz = area_form(0, 1)

        Fx_k, Fy_k, Fz_k = xp.fft.fftn(Fx), xp.fft.fftn(Fy), xp.fft.fftn(Fz)
        Ax_k = xp.where(self.K2 > 1e-12, 1j * (self.KY * Fz_k - self.KZ * Fy_k) / self.K2_safe, 0.0)
        Ay_k = xp.where(self.K2 > 1e-12, 1j * (self.KZ * Fx_k - self.KX * Fz_k) / self.K2_safe, 0.0)
        Az_k = xp.where(self.K2 > 1e-12, 1j * (self.KX * Fy_k - self.KY * Fx_k) / self.K2_safe, 0.0)

        Ax = xp.fft.ifftn(Ax_k).real
        Ay = xp.fft.ifftn(Ay_k).real
        Az = xp.fft.ifftn(Az_k).real
        return -float(xp.sum(Fx * Ax + Fy * Ay + Fz * Az) * self.dV)

    def advect_skyrme_texture(self, n_vec: tuple):
        shift_z = -self.cfg.v_z * self.cfg.dt
        phase_shift = xp.exp(1j * self.KZ * shift_z)
        advected = tuple(xp.fft.ifftn(xp.fft.fftn(comp) * phase_shift).real for comp in n_vec)
        norm = xp.sqrt(advected[0] ** 2 + advected[1] ** 2 + advected[2] ** 2) + 1e-12
        return tuple(comp / norm for comp in advected)

    def compute_physical_topological_current(self, psi, n_vec: tuple):
        gx, gy, gz = self.grad(psi)
        jx = xp.imag(xp.conj(psi) * gx)
        jy = xp.imag(xp.conj(psi) * gy)
        jz = xp.imag(xp.conj(psi) * gz)

        rho = xp.abs(psi) ** 2
        n1, n2, n3 = n_vec
        dn1 = [g.real for g in self.grad(n1)]
        dn2 = [g.real for g in self.grad(n2)]
        dn3 = [g.real for g in self.grad(n3)]

        Fx = (n1 * (dn2[1] * dn3[2] - dn3[1] * dn2[2])
              + n2 * (dn3[1] * dn1[2] - dn1[1] * dn3[2])
              + n3 * (dn1[1] * dn2[2] - dn2[1] * dn1[2])) / (4.0 * np.pi)
        Fy = (n1 * (dn2[2] * dn3[0] - dn3[2] * dn2[0])
              + n2 * (dn3[2] * dn1[0] - dn1[2] * dn3[0])
              + n3 * (dn1[2] * dn2[0] - dn2[2] * dn1[0])) / (4.0 * np.pi)
        Fz = (n1 * (dn2[0] * dn3[1] - dn3[0] * dn2[1])
              + n2 * (dn3[0] * dn1[1] - dn1[0] * dn3[1])
              + n3 * (dn1[0] * dn2[1] - dn2[0] * dn1[1])) / (4.0 * np.pi)

        cx_F, cy_F, cz_F = self.curl(Fx, Fy, Fz)
        mask = self.cfg.g_em * self.defect_mask
        return (
            mask * (jx + 0.85 * rho * cx_F),
            mask * (jy + 0.85 * rho * cy_F),
            mask * (jz + 0.85 * rho * cz_F),
        )

    def signed_poynting_power(self, E: list, B: list) -> float:
        c2 = self.cfg.c ** 2
        Sx = c2 * (E[1] * B[2] - E[2] * B[1])
        Sy = c2 * (E[2] * B[0] - E[0] * B[2])
        Sz = c2 * (E[0] * B[1] - E[1] * B[0])
        S_rad = Sx * self.r_hat[0] + Sy * self.r_hat[1] + Sz * self.r_hat[2]
        return float(xp.sum(S_rad * self.flux_shell) * self.dV)

    def step_fields(self, psi, n_vec: Optional[tuple], E: list, B: list, P: list, P_dot: list):
        dt = self.cfg.dt
        c2 = self.cfg.c ** 2

        if psi is not None and n_vec is not None:
            rho = xp.abs(psi) ** 2
            V_cq = -self.cfg.cq_alpha * rho + self.cfg.cq_beta * (rho ** 2)
            V_def = 0.25 * self.cfg.defect_chi0 * self.defect_mask

            E_sq = E[0] ** 2 + E[1] ** 2 + E[2] ** 2
            helicity_density = E[0] * B[0] + E[1] * B[1] + E[2] * B[2]
            V_back = self.cfg.g_back * (E_sq + 2.5 * helicity_density)

            psi = psi * xp.exp(-0.5j * dt * (V_cq + V_def + V_back))
            psi_k = xp.fft.fftn(psi)
            psi_k *= xp.exp(-0.5j * dt * self.K2)
            psi = xp.fft.ifftn(psi_k)

            rho = xp.abs(psi) ** 2
            V_cq = -self.cfg.cq_alpha * rho + self.cfg.cq_beta * (rho ** 2)
            psi = psi * xp.exp(-0.5j * dt * (V_cq + V_def + V_back))

            n_vec = self.advect_skyrme_texture(n_vec)
            Jx, Jy, Jz = self.compute_physical_topological_current(psi, n_vec)
        else:
            z = xp.zeros_like(self.X)
            Jx, Jy, Jz = z, z, z

        w0_sq = self.cfg.omega_0 ** 2
        chi_mask = self.cfg.defect_chi0 * self.defect_mask
        for i, J_comp in enumerate((Jx, Jy, Jz)):
            acc_P = chi_mask * (E[i] + J_comp) - w0_sq * P[i] - self.cfg.gamma_2 * P_dot[i]
            P_dot[i] = (P_dot[i] + dt * acc_P) * self.sponge
            P[i] = (P[i] + dt * P_dot[i]) * self.sponge

        curlE_x, curlE_y, curlE_z = self.curl(E[0], E[1], E[2])
        B[0] = (B[0] - dt * curlE_x) * self.sponge
        B[1] = (B[1] - dt * curlE_y) * self.sponge
        B[2] = (B[2] - dt * curlE_z) * self.sponge

        curlB_x, curlB_y, curlB_z = self.curl(B[0], B[1], B[2])
        E[0] = (E[0] + dt * (c2 * curlB_x - Jx - P_dot[0])) * self.sponge
        E[1] = (E[1] + dt * (c2 * curlB_y - Jy - P_dot[1])) * self.sponge
        E[2] = (E[2] + dt * (c2 * curlB_z - Jz - P_dot[2])) * self.sponge

        p_flux = self.signed_poynting_power(E, B)
        return psi, n_vec, E, B, P, P_dot, p_flux

    @staticmethod
    def ppt_metrics_2qubit(rho_4x4: np.ndarray) -> Tuple[float, float, np.ndarray]:
        rho_pt = rho_4x4.reshape(2, 2, 2, 2).swapaxes(1, 3).reshape(4, 4)
        eigvals = np.linalg.eigvalsh(rho_pt)
        min_eig = float(np.min(eigvals))
        negativity = float(np.sum(np.abs(eigvals[eigvals < -1e-14])))
        return min_eig, negativity, eigvals

    @staticmethod
    def ppt_metrics_2x3(rho_6x6: np.ndarray) -> Tuple[float, float, np.ndarray]:
        rho_pt = rho_6x6.reshape(2, 3, 2, 3).swapaxes(1, 3).reshape(6, 6)
        eigvals = np.linalg.eigvalsh(rho_pt)
        min_eig = float(np.min(eigvals))
        negativity = float(np.sum(np.abs(eigvals[eigvals < -1e-14])))
        return min_eig, negativity, eigvals

    @staticmethod
    def horodecki_chsh(rho_ab: np.ndarray) -> Tuple[float, np.ndarray]:
        sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        paulis = [sx, sy, sz]
        T = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                T[i, j] = float(np.real(np.trace(rho_ab @ np.kron(paulis[i], paulis[j]))))
        eigvals = np.linalg.eigvalsh(T.T @ T)
        s_max = float(2.0 * np.sqrt(max(0.0, eigvals[-1] + eigvals[-2])))
        return s_max, T

    def run_single_hopfion_tomography(
        self,
        postselect_single_photon: bool = False,
        verify_hopf_invariant: bool = True,
    ) -> Dict[str, object]:
        steps = self.cfg.resolved_steps()
        z_start = -0.34 * self.cfg.L
        d_half = 0.5 * self.cfg.path_sep
        zeros_real = lambda: [xp.zeros_like(self.X) for _ in range(3)]

        stage1_psi = {}
        stage1_fields = {}
        E_pos_phasors = {}
        signed_poynting_energy = {}
        outward_poynting_energy = {}
        q_hopf_initial = 0.0
        q_hopf_final = 0.0

        for label, sign in [("L", -1.0), ("R", +1.0)]:
            psi, n_vec = self.init_hopfion_q1(x0=sign * d_half, y0=0.0, z0=z_start)
            if verify_hopf_invariant and label == "L":
                q_hopf_initial = self.compute_hopf_invariant(n_vec)

            E, B, P, Pdot = zeros_real(), zeros_real(), zeros_real(), zeros_real()
            E_pos_x = xp.zeros_like(self.X, dtype=xp.complex128)
            E_pos_y = xp.zeros_like(self.X, dtype=xp.complex128)

            e_signed = 0.0
            e_outward = 0.0
            for step_idx in range(steps):
                t = step_idx * self.cfg.dt
                psi, n_vec, E, B, P, Pdot, p_flux = self.step_fields(psi, n_vec, E, B, P, Pdot)
                e_signed += p_flux * self.cfg.dt
                e_outward += max(0.0, p_flux) * self.cfg.dt

                phasor = np.exp(1j * self.cfg.omega_0 * t) * self.cfg.dt
                E_pos_x += E[0] * phasor
                E_pos_y += E[1] * phasor

            if verify_hopf_invariant and label == "L":
                q_hopf_final = self.compute_hopf_invariant(n_vec)

            stage1_psi[label] = psi
            stage1_fields[label] = (E, B, P, Pdot)
            E_pos_phasors[label] = (E_pos_x, E_pos_y)
            signed_poynting_energy[label] = e_signed
            outward_poynting_energy[label] = e_outward

        r_center = xp.sqrt(self.X ** 2 + self.Y ** 2 + self.Z ** 2)
        far_mask = (r_center > 1.8 * self.cfg.defect_radius).astype(float)

        mode_L = decompose_spatiotemporal_circular_wavepacket(
            E_pos_phasors["L"][0], E_pos_phasors["L"][1], far_mask, self.dV
        )
        mode_R = decompose_spatiotemporal_circular_wavepacket(
            E_pos_phasors["R"][0], E_pos_phasors["R"][1], far_mask, self.dV
        )

        e_net_L = max(0.0, signed_poynting_energy["L"])
        e_net_R = max(0.0, signed_poynting_energy["R"])
        n_bar_L = e_net_L / max(self.cfg.omega_0, 1e-8)
        n_bar_R = e_net_R / max(self.cfg.omega_0, 1e-8)

        shift_cells = int(round(self.cfg.path_sep / self.dx))
        overlap_1 = complex(
            xp.sum(
                xp.conj(stage1_psi["L"]) * xp.roll(stage1_psi["R"], shift=-shift_cells, axis=0)
            )
            * self.dV
        )
        vis_1 = min(1.0, abs(overlap_1))

        rho_6x6, prob_stats = build_spatiotemporal_branch_density_matrix(
            mode_L=mode_L,
            mode_R=mode_R,
            n_bar_L=n_bar_L,
            n_bar_R=n_bar_R,
            soliton_overlap_vis=vis_1,
            dV=self.dV,
        )

        idx_1ph = [1, 2, 4, 5]
        rho_1ph_unnorm = rho_6x6[np.ix_(idx_1ph, idx_1ph)]
        p_single_cond_01 = prob_stats["P1_conditional_01_sector"]

        if postselect_single_photon:
            if p_single_cond_01 < 1e-12:
                raise ZeroEmissionEventError(
                    f"Cannot condition on single-photon detection: P1 = {p_single_cond_01:.3e} < 1e-12."
                )
            rho_cond_4x4 = rho_1ph_unnorm / p_single_cond_01
            min_ppt, negativity, ppt_eigs = self.ppt_metrics_2qubit(rho_cond_4x4)
            rho_out = rho_cond_4x4
        else:
            min_ppt, negativity, ppt_eigs = self.ppt_metrics_2x3(rho_6x6)
            rho_out = rho_6x6

        if p_single_cond_01 >= 1e-12:
            rho_cond_4x4 = rho_1ph_unnorm / p_single_cond_01
            cond_min_ppt, cond_negativity, _ = self.ppt_metrics_2qubit(rho_cond_4x4)
        else:
            cond_min_ppt, cond_negativity = 0.0, 0.0

        return {
            "entangled_ppt_violated": bool(min_ppt < -1e-6),
            "min_ppt_eigenvalue": min_ppt,
            "negativity": negativity,
            "conditional_1ph_min_ppt": cond_min_ppt,
            "conditional_1ph_negativity": cond_negativity,
            "P1_unconditional_poisson": prob_stats["P1_unconditional_mean"],
            "P1_conditional_01_sector": p_single_cond_01,
            "P0_vacuum_sector": prob_stats["P0_vacuum_sector"],
            "P_ge2_truncation_residual": prob_stats["P_ge2_truncation_residual"],
            "spatial_overlap_RR_abs": prob_stats["spatial_overlap_RR_abs"],
            "spatial_overlap_LL_abs": prob_stats["spatial_overlap_LL_abs"],
            "branch_L_helicity_R_fraction": float(np.abs(mode_L["pol_vec"][0]) ** 2),
            "branch_R_helicity_R_fraction": float(np.abs(mode_R["pol_vec"][0]) ** 2),
            "path_coherence_visibility": vis_1,
            "signed_poynting_energy": 0.5 * (signed_poynting_energy["L"] + signed_poynting_energy["R"]),
            "outward_poynting_energy": 0.5 * (outward_poynting_energy["L"] + outward_poynting_energy["R"]),
            "hopf_invariant_initial": q_hopf_initial,
            "hopf_invariant_final": q_hopf_final,
            "ppt_eigenvalues": ppt_eigs,
            "rho_joint": rho_out,
            "_stage1_fields": stage1_fields,
        }

    def run_two_hopfion_bell_sweep(
        self,
        delay_steps_list: Optional[List[int]] = None,
        stage1_fields: Optional[dict] = None,
        allow_zero_herald_unconditional: bool = False,
    ) -> Dict[int, Dict[str, object]]:
        if delay_steps_list is None:
            delay_steps_list = [self.cfg.delay_steps]

        steps = self.cfg.resolved_steps()
        z_start = -0.34 * self.cfg.L
        d_half = 0.5 * self.cfg.path_sep
        zeros = lambda: [xp.zeros_like(self.X) for _ in range(3)]

        if stage1_fields is None:
            stage1_fields = {}
            for label, sign in [("L", -1.0), ("R", +1.0)]:
                psi1, n1 = self.init_hopfion_q1(x0=sign * d_half, y0=0.0, z0=z_start)
                E, B, P, Pdot = zeros(), zeros(), zeros(), zeros()
                for _ in range(steps):
                    psi1, n1, E, B, P, Pdot, _ = self.step_fields(psi1, n1, E, B, P, Pdot)
                stage1_fields[label] = (E, B, P, Pdot)

        sorted_delays = sorted(set(delay_steps_list))
        max_delay = sorted_delays[-1]
        checkpoints: Dict[int, dict] = {d: {} for d in sorted_delays}

        for label in ["L", "R"]:
            E = [arr.copy() for arr in stage1_fields[label][0]]
            B = [arr.copy() for arr in stage1_fields[label][1]]
            P = [arr.copy() for arr in stage1_fields[label][2]]
            Pdot = [arr.copy() for arr in stage1_fields[label][3]]

            if 0 in checkpoints:
                checkpoints[0][label] = (
                    [a.copy() for a in E],
                    [a.copy() for a in B],
                    [a.copy() for a in P],
                    [a.copy() for a in Pdot],
                )

            for step_idx in range(1, max_delay + 1):
                _, _, E, B, P, Pdot, _ = self.step_fields(None, None, E, B, P, Pdot)
                if step_idx in checkpoints:
                    checkpoints[step_idx][label] = (
                        [a.copy() for a in E],
                        [a.copy() for a in B],
                        [a.copy() for a in P],
                        [a.copy() for a in Pdot],
                    )

        results_by_delay: Dict[int, Dict[str, object]] = {}

        for d_steps in sorted_delays:
            joint_amp = {}
            em_states = {}

            for b1 in ["L", "R"]:
                E_in, B_in, P_in, Pdot_in = checkpoints[d_steps][b1]
                for b2, sign2 in [("L", -1.0), ("R", +1.0)]:
                    E = [arr.copy() for arr in E_in]
                    B = [arr.copy() for arr in B_in]
                    P = [arr.copy() for arr in P_in]
                    Pdot = [arr.copy() for arr in Pdot_in]

                    psi2, n2 = self.init_hopfion_q1(x0=sign2 * d_half, y0=0.0, z0=z_start)
                    for _ in range(steps):
                        psi2, n2, E, B, P, Pdot, _ = self.step_fields(psi2, n2, E, B, P, Pdot)

                    em_states[(b1, b2)] = xp.stack([
                        E[0] + 1j * self.cfg.c * B[0],
                        E[1] + 1j * self.cfg.c * B[1],
                        E[2] + 1j * self.cfg.c * B[2],
                    ], axis=0)

                    psi2_ref, _ = self.init_hopfion_q1(
                        x0=sign2 * d_half,
                        y0=0.0,
                        z0=z_start + self.cfg.v_z * steps * self.cfg.dt,
                    )
                    ov2 = complex(xp.sum(xp.conj(psi2_ref) * psi2) * self.dV)
                    phase2 = np.exp(1j * np.angle(ov2)) if abs(ov2) > 1e-12 else 1.0
                    norm2 = float(xp.sqrt(xp.sum(xp.abs(psi2) ** 2) * self.dV))
                    joint_amp[(b1, b2)] = 0.5 * norm2 * phase2

            rho_12, p_herald = compute_attenuation_sensitive_herald(
                em_states=em_states,
                joint_amp=joint_amp,
                omega_0=self.cfg.omega_0,
                detector_efficiency=self.cfg.detector_efficiency,
                dV=self.dV,
                allow_zero_herald_unconditional=allow_zero_herald_unconditional,
            )

            dt_delay = d_steps * self.cfg.dt
            coherence_decay = float(np.exp(-self.cfg.gamma_2 * dt_delay))
            coh_matrix = np.array([
                [1.0, coherence_decay, coherence_decay, coherence_decay],
                [coherence_decay, 1.0, coherence_decay, coherence_decay],
                [coherence_decay, coherence_decay, 1.0, coherence_decay],
                [coherence_decay, coherence_decay, coherence_decay, 1.0],
            ])
            rho_12 = rho_12 * coh_matrix
            rho_12 /= np.trace(rho_12)

            s_max, T_tensor = self.horodecki_chsh(rho_12)
            min_ppt, neg_12, _ = self.ppt_metrics_2qubit(rho_12)

            results_by_delay[d_steps] = {
                "bell_S_max": s_max,
                "bell_violated": bool(s_max > 2.0),
                "herald_click_probability_P_herald": p_herald,
                "min_ppt_eigenvalue": min_ppt,
                "negativity_12": neg_12,
                "coherence_decay_factor": coherence_decay,
                "correlation_tensor_T": T_tensor,
                "rho_12": rho_12,
            }

        return results_by_delay


# =============================================================================
# 4. Thin-Crystal Bremsstrahlung Ghost-Imaging Engine (Canonical [x, k] = i)
# =============================================================================

class DIRM3DBremsstrahlungGhostImaging:
    CANONICAL_EPR_BOUND: float = 1.0

    def __init__(self, cfg: BremsstrahlungGhostConfig):
        self.cfg = cfg
        self.dx = cfg.L / cfg.N
        self.dV = self.dx ** 3

        x = xp.linspace(-cfg.L / 2, cfg.L / 2, cfg.N, endpoint=False)
        self.X, self.Y, self.Z = xp.meshgrid(x, x, x, indexing="ij")
        self.x_1d = np.linspace(-cfg.L / 2, cfg.L / 2, cfg.N, endpoint=False)

        k_1d = 2.0 * np.pi * np.fft.fftfreq(cfg.N, d=self.dx)
        self.k_1d_shifted = np.fft.fftshift(k_1d)
        k_xp = xp.asarray(k_1d)
        self.KX, self.KY, self.KZ = xp.meshgrid(k_xp, k_xp, k_xp, indexing="ij")
        self.K2 = self.KX ** 2 + self.KY ** 2 + self.KZ ** 2

        r_box = xp.sqrt(self.X ** 2 + self.Y ** 2 + self.Z ** 2)
        r_max = 0.46 * cfg.L
        self.sponge = xp.exp(-xp.maximum(0.0, (r_box - r_max) / (0.08 * cfg.L)) ** 2)

        z_envelope = xp.exp(-(self.Z / (0.5 * cfg.slab_thickness)) ** 4)
        g_lat = 2.0 * np.pi / cfg.crystal_period
        lattice_corrugation = 0.5 * (
            xp.cos(g_lat * self.X)
            + xp.cos(g_lat * self.Y)
            + 0.5 * xp.cos(g_lat * (self.X + self.Y))
            + 0.5 * xp.cos(g_lat * (self.X - self.Y))
        )
        self.slab_mask = z_envelope
        self.V_crystal = cfg.slab_potential * z_envelope * (1.0 + 0.65 * lattice_corrugation)

    def init_collimated_hopfion(self, kx_in: float = 0.0, ky_in: float = 0.0, z0: float = -3.6):
        dz = self.Z - z0
        r2 = self.X ** 2 + self.Y ** 2 + dz ** 2
        R0 = self.cfg.hopfion_radius

        denom = r2 + R0 ** 2
        u1 = 2.0 * R0 * (self.X + 1j * self.Y) / denom
        u2 = (2.0 * R0 * dz + 1j * (r2 - R0 ** 2)) / denom

        r_perp2 = self.X ** 2 + self.Y ** 2
        envelope = xp.exp(-r_perp2 / (3.2 * R0 ** 2) - (dz ** 2) / (1.8 * R0 ** 2))
        hopf_phase = xp.angle(u1 * xp.conj(u2))
        carrier = kx_in * self.X + ky_in * self.Y + self.cfg.v_z * dz

        psi = envelope * xp.exp(1j * (hopf_phase + carrier))
        norm = xp.sqrt(xp.sum(xp.abs(psi) ** 2) * self.dV)
        return psi / norm

    def grad(self, field):
        f_k = xp.fft.fftn(field)
        return (
            xp.fft.ifftn(1j * self.KX * f_k),
            xp.fft.ifftn(1j * self.KY * f_k),
            xp.fft.ifftn(1j * self.KZ * f_k),
        )

    def curl(self, Fx, Fy, Fz):
        Fx_k, Fy_k, Fz_k = xp.fft.fftn(Fx), xp.fft.fftn(Fy), xp.fft.fftn(Fz)
        cx = xp.fft.ifftn(1j * (self.KY * Fz_k - self.KZ * Fy_k)).real
        cy = xp.fft.ifftn(1j * (self.KZ * Fx_k - self.KX * Fz_k)).real
        cz = xp.fft.ifftn(1j * (self.KX * Fy_k - self.KY * Fx_k)).real
        return cx, cy, cz

    def step_bremsstrahlung_scattering(self, psi, E: list, B: list, P: list, P_dot: list):
        dt = self.cfg.dt
        c2 = self.cfg.c ** 2

        rho = xp.abs(psi) ** 2
        V_cq = -self.cfg.cq_alpha * rho + self.cfg.cq_beta * (rho ** 2)
        E_sq = E[0] ** 2 + E[1] ** 2 + E[2] ** 2
        V_tot = V_cq + self.V_crystal + 0.06 * E_sq

        psi = psi * xp.exp(-0.5j * dt * V_tot)
        psi_k = xp.fft.fftn(psi)
        psi_k *= xp.exp(-0.5j * dt * self.K2)
        psi = xp.fft.ifftn(psi_k)

        rho = xp.abs(psi) ** 2
        V_cq = -self.cfg.cq_alpha * rho + self.cfg.cq_beta * (rho ** 2)
        psi = psi * xp.exp(-0.5j * dt * (V_cq + self.V_crystal + 0.06 * E_sq))

        gx, gy, gz = self.grad(psi)
        vx_cryst, vy_cryst, vz_cryst = self.grad(self.V_crystal)

        Jx = self.cfg.g_brem * self.slab_mask * (xp.imag(xp.conj(psi) * gx) - 0.85 * vx_cryst.real * rho)
        Jy = self.cfg.g_brem * self.slab_mask * (xp.imag(xp.conj(psi) * gy) - 0.85 * vy_cryst.real * rho)
        Jz = self.cfg.g_brem * self.slab_mask * (xp.imag(xp.conj(psi) * gz) - 0.45 * vz_cryst.real * rho)

        w0_sq = self.cfg.omega_0 ** 2
        chi_slab = 2.5 * self.slab_mask
        for i, J_comp in enumerate((Jx, Jy, Jz)):
            acc_P = chi_slab * (E[i] + J_comp) - w0_sq * P[i] - self.cfg.gamma_2 * P_dot[i]
            P_dot[i] = (P_dot[i] + dt * acc_P) * self.sponge
            P[i] = (P[i] + dt * P_dot[i]) * self.sponge

        curlE_x, curlE_y, curlE_z = self.curl(E[0], E[1], E[2])
        B[0] = (B[0] - dt * curlE_x) * self.sponge
        B[1] = (B[1] - dt * curlE_y) * self.sponge
        B[2] = (B[2] - dt * curlE_z) * self.sponge

        curlB_x, curlB_y, curlB_z = self.curl(B[0], B[1], B[2])
        E[0] = (E[0] + dt * (c2 * curlB_x - Jx - P_dot[0])) * self.sponge
        E[1] = (E[1] + dt * (c2 * curlB_y - Jy - P_dot[1])) * self.sponge
        E[2] = (E[2] + dt * (c2 * curlB_z - Jz - P_dot[2])) * self.sponge

        return psi, E, B, P, P_dot

    @staticmethod
    def _to_numpy(arr) -> np.ndarray:
        return xp.asnumpy(arr) if USING_GPU else np.asarray(arr)

    def run_ghost_imaging_experiment(self, plot_path: Optional[Path] = None) -> Dict[str, object]:
        N = self.cfg.N
        side = int(round(np.sqrt(self.cfg.n_recoil_modes)))
        q_span = 1.65
        q_vals = np.linspace(-q_span, q_span, side)

        joint_k_amp = np.zeros((N, N, N, N), dtype=np.complex128)
        joint_x_amp = np.zeros((N, N, N, N), dtype=np.complex128)

        zeros = lambda: [xp.zeros_like(self.X) for _ in range(3)]
        far_z_mask = (xp.abs(self.Z) > 1.2 * self.cfg.slab_thickness).astype(float)
        forward_mask = (self.Z > 0.5 * self.cfg.slab_thickness).astype(float)
        XX_2d, YY_2d = np.meshgrid(self.x_1d, self.x_1d, indexing="ij")

        for qx_kick in q_vals:
            for qy_kick in q_vals:
                psi = self.init_collimated_hopfion(kx_in=-0.5 * qx_kick, ky_in=-0.5 * qy_kick, z0=-3.6)
                E, B, P, Pdot = zeros(), zeros(), zeros(), zeros()

                for _ in range(self.cfg.steps):
                    psi, E, B, P, Pdot = self.step_bremsstrahlung_scattering(psi, E, B, P, Pdot)

                psi_2d_x = self._to_numpy(xp.sum(psi * forward_mask, axis=2) * self.dx)
                psi_2d_k = np.fft.fftshift(np.fft.fft2(psi_2d_x)) * (self.dx ** 2)

                E_trans_x = self._to_numpy(
                    xp.sum((E[0] + 1j * E[1]) * far_z_mask, axis=2) * self.dx
                )
                recoil_phase = np.exp(1j * (qx_kick * XX_2d + qy_kick * YY_2d))
                gamma_2d_x = E_trans_x * recoil_phase
                gamma_2d_k = np.fft.fftshift(np.fft.fft2(gamma_2d_x)) * (self.dx ** 2)

                weight = np.exp(-(qx_kick ** 2 + qy_kick ** 2) / (2.0 * (1.25 ** 2)))
                joint_k_amp += weight * np.einsum("ij,kl->ijkl", psi_2d_k, gamma_2d_k)
                joint_x_amp += weight * np.einsum("ij,kl->ijkl", psi_2d_x, gamma_2d_x)

        P_k = np.abs(joint_k_amp) ** 2
        if np.sum(P_k) < 1e-18:
            raise ZeroEmissionEventError("Zero Bremsstrahlung emission in ghost-imaging channel.")
        P_k /= np.sum(P_k)

        P_x = np.abs(joint_x_amp) ** 2
        P_x /= np.sum(P_x)

        P_x_1d = np.sum(P_x, axis=(1, 3))
        P_x_1d /= np.sum(P_x_1d)
        Xe_grid, Xg_grid = np.meshgrid(self.x_1d, self.x_1d, indexing="ij")
        diff_x = Xe_grid - Xg_grid
        var_x_minus = float(
            np.sum(P_x_1d * (diff_x ** 2)) - (np.sum(P_x_1d * diff_x)) ** 2
        )

        P_k_1d = np.sum(P_k, axis=(1, 3))
        P_k_1d /= np.sum(P_k_1d)
        Ke_grid, Kg_grid = np.meshgrid(self.k_1d_shifted, self.k_1d_shifted, indexing="ij")
        sum_k = Ke_grid + Kg_grid
        var_k_plus = float(
            np.sum(P_k_1d * (sum_k ** 2)) - (np.sum(P_k_1d * sum_k)) ** 2
        )

        delta_epr = var_x_minus * var_k_plus
        epr_violated = bool(delta_epr < self.CANONICAL_EPR_BOUND)

        mean_ke = np.sum(P_k_1d * Ke_grid)
        mean_kg = np.sum(P_k_1d * Kg_grid)
        cov_k = np.sum(P_k_1d * (Ke_grid - mean_ke) * (Kg_grid - mean_kg))
        std_ke = np.sqrt(np.sum(P_k_1d * (Ke_grid - mean_ke) ** 2)) + 1e-12
        std_kg = np.sqrt(np.sum(P_k_1d * (Kg_grid - mean_kg) ** 2)) + 1e-12
        pearson_k = float(cov_k / (std_ke * std_kg))

        QX, QY = np.meshgrid(self.k_1d_shifted, self.k_1d_shifted, indexing="ij")
        slit_1 = (np.abs(QX + 0.85) < 0.32) & (np.abs(QY) < 1.35)
        slit_2 = (np.abs(QX - 0.85) < 0.32) & (np.abs(QY) < 1.35)
        pinhole = ((QX - 0.0) ** 2 + (QY - 1.15) ** 2) < (0.38 ** 2)
        ghost_mask = (slit_1 | slit_2 | pinhole).astype(np.float64)

        ghost_image = np.einsum("ijkl,kl->ij", P_k, ghost_mask)
        ghost_image /= np.max(ghost_image) + 1e-12

        marginal_electron_k = np.sum(P_k, axis=(2, 3))
        marginal_electron_k /= np.max(marginal_electron_k) + 1e-12

        target_inv = np.flip(ghost_mask, axis=(0, 1))
        fg = ghost_image[target_inv > 0.5]
        bg = ghost_image[target_inv <= 0.5]
        cnr = float((np.mean(fg) - np.mean(bg)) / (np.std(bg) + 1e-6)) if len(fg) > 0 else 0.0

        if plot_path is not None and HAS_MPL:
            plot_path.parent.mkdir(parents=True, exist_ok=True)
            fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.8))
            im0 = axes[0, 0].pcolormesh(self.k_1d_shifted, self.k_1d_shifted, P_k_1d.T, shading="auto", cmap="inferno")
            plt.colorbar(im0, ax=axes[0, 0], label="Joint Probability")
            axes[0, 0].plot(self.k_1d_shifted, -self.k_1d_shifted, "c--", lw=1.2)
            axes[0, 0].set_xlim(-3.2, 3.2)
            axes[0, 0].set_ylim(-3.2, 3.2)
            axes[0, 0].set_title(f"(a) Momentum Anti-Correlation ($r = {pearson_k:.3f}$)", fontweight="bold")

            axes[0, 1].pcolormesh(self.k_1d_shifted, self.k_1d_shifted, ghost_mask.T, shading="auto", cmap="gray")
            axes[0, 1].set_xlim(-3.2, 3.2)
            axes[0, 1].set_ylim(-3.2, 3.2)
            axes[0, 1].set_title("(b) Photon Bucket Aperture Mask", fontweight="bold")

            im2 = axes[1, 0].pcolormesh(self.k_1d_shifted, self.k_1d_shifted, marginal_electron_k.T, shading="auto", cmap="viridis")
            plt.colorbar(im2, ax=axes[1, 0])
            axes[1, 0].set_xlim(-3.2, 3.2)
            axes[1, 0].set_ylim(-3.2, 3.2)
            axes[1, 0].set_title("(c) Unconditioned Hopfion Singles", fontweight="bold")

            im3 = axes[1, 1].pcolormesh(self.k_1d_shifted, self.k_1d_shifted, ghost_image.T, shading="auto", cmap="magma")
            plt.colorbar(im3, ax=axes[1, 1])
            axes[1, 1].set_xlim(-3.2, 3.2)
            axes[1, 1].set_ylim(-3.2, 3.2)
            axes[1, 1].set_title(f"(d) Coincidence Ghost Image (CNR = {cnr:.2f})", fontweight="bold")

            plt.tight_layout()
            plt.savefig(plot_path, dpi=220)
            plt.close(fig)

        return {
            "backend": "CuPy (GPU)" if USING_GPU else "NumPy (CPU)",
            "var_x_minus": round(var_x_minus, 5),
            "var_k_plus": round(var_k_plus, 5),
            "mancini_reid_delta_epr": round(delta_epr, 5),
            "epr_bound_canonical": self.CANONICAL_EPR_BOUND,
            "epr_entanglement_violated": epr_violated,
            "momentum_pearson_r": round(pearson_k, 5),
            "ghost_image_cnr": round(cnr, 4),
        }


# =============================================================================
# 5. Sweep Runners (Convergence, Cherenkov/Transition, Cavity Memory)
# =============================================================================

def vz_to_tem_kev(v_z: float, c_lat: float) -> Tuple[float, float]:
    beta = min(0.9999, abs(v_z) / c_lat)
    gamma = 1.0 / np.sqrt(1.0 - beta ** 2)
    return beta, 511.0 * (gamma - 1.0)


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_convergence_benchmark(
    resolutions: List[int],
    velocities: List[float],
    csv_path: Path,
) -> List[Dict[str, float]]:
    base_cfg = DIRM3DSuiteConfig()
    z_travel = 0.68 * base_cfg.L
    records = []

    for N in resolutions:
        dx = base_cfg.L / N
        k_nyq = np.pi / dx
        dt_kinetic = base_cfg.dt * ((48.0 / N) ** 2)
        dt_cfl = 0.40 * dx / base_cfg.c
        dt = min(dt_kinetic, dt_cfl)

        for v_z in velocities:
            steps = max(24, int(round((z_travel / v_z) / dt)))
            cfg = replace(base_cfg, N=N, dt=dt, v_z=v_z, steps_per_hopfion=steps)
            t0 = time.perf_counter()
            res = DIRM3DHybridEngine(cfg).run_single_hopfion_tomography()
            elapsed = time.perf_counter() - t0

            row = {
                "N": N,
                "dx": round(dx, 5),
                "dt": round(dt, 6),
                "v_z": v_z,
                "k_over_k_nyquist": round(v_z / k_nyq, 4),
                "steps": steps,
                "hopf_invariant_final": round(float(res["hopf_invariant_final"]), 5),
                "path_coherence_visibility": round(float(res["path_coherence_visibility"]), 5),
                "negativity": round(float(res["negativity"]), 5),
                "min_ppt_eigenvalue": round(float(res["min_ppt_eigenvalue"]), 5),
                "conditional_1ph_negativity": round(float(res["conditional_1ph_negativity"]), 5),
                "P1_unconditional_poisson": round(float(res["P1_unconditional_poisson"]), 6),
                "signed_poynting_energy": round(float(res["signed_poynting_energy"]), 6),
                "runtime_sec": round(elapsed, 2),
            }
            records.append(row)
            print(
                f"N={N:3d} | v_z={v_z:5.3f} | k/k_Nyq={row['k_over_k_nyquist']:5.3f} | "
                f"N_1ph={row['conditional_1ph_negativity']:7.5f} [{elapsed:.2f}s]"
            )

    _write_csv(csv_path, records)
    return records


def run_cherenkov_benchmark(
    N: int,
    velocities: List[float],
    csv_path: Path,
    plot_path: Optional[Path] = None,
) -> List[Dict[str, object]]:
    base_cfg = DIRM3DSuiteConfig(N=N)
    v_c = base_cfg.bulk_cherenkov_threshold_velocity()
    records = []

    for v_z in velocities:
        beta, k_kev = vz_to_tem_kev(v_z, base_cfg.c)
        cfg = replace(base_cfg, v_z=v_z)
        engine = DIRM3DHybridEngine(cfg)

        tomo = engine.run_single_hopfion_tomography(postselect_single_photon=False)
        bell = engine.run_two_hopfion_bell_sweep(
            delay_steps_list=[cfg.delay_steps],
            stage1_fields=tomo["_stage1_fields"],
        )[cfg.delay_steps]

        regime = (
            "SUPER-CHERENKOV"
            if v_z > v_c + 0.02
            else ("BULK-CROSSOVER" if abs(v_z - v_c) <= 0.02 else "INTERFACE-TRANSITION")
        )
        row = {
            "v_z": round(v_z, 4),
            "beta": round(beta, 4),
            "tem_energy_kev": round(k_kev, 2),
            "v_over_vc": round(v_z / v_c, 4),
            "signed_poynting_energy": round(float(tomo["signed_poynting_energy"]), 6),
            "P1_unconditional_poisson": round(float(tomo["P1_unconditional_poisson"]), 6),
            "negativity": round(float(tomo["negativity"]), 5),
            "min_ppt_eigenvalue": round(float(tomo["min_ppt_eigenvalue"]), 5),
            "conditional_1ph_negativity": round(float(tomo["conditional_1ph_negativity"]), 5),
            "bell_S_max": round(float(bell["bell_S_max"]), 5),
            "herald_click_probability_P_herald": round(float(bell["herald_click_probability_P_herald"]), 6),
            "regime": regime,
        }
        records.append(row)
        print(
            f"v_z={row['v_z']:5.3f} ({row['tem_energy_kev']:6.1f} keV) | "
            f"N_1ph={row['conditional_1ph_negativity']:7.5f} | Bell S={row['bell_S_max']:7.5f} [{regime}]"
        )

    _write_csv(csv_path, records)

    if plot_path is not None and HAS_MPL:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        vz_arr = np.array([r["v_z"] for r in records])
        neg_arr = np.array([r["conditional_1ph_negativity"] for r in records])
        s_arr = np.array([r["bell_S_max"] for r in records])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 6.8), sharex=True)
        ax1.plot(vz_arr, neg_arr, "o-", color="#1f77b4", lw=2.0)
        ax1.axvline(v_c, color="crimson", ls="--", lw=1.3, label=f"Bulk Crossover v_c={v_c:.2f}")
        ax1.set_ylabel(r"Conditional Negativity $\mathcal{N}_{1\gamma}$")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(vz_arr, s_arr, "D-", color="#6a3d9a", lw=2.0)
        ax2.axhline(2.0, color="black", ls="-.", lw=1.2)
        ax2.set_xlabel(r"Hopfion Velocity $v_z$")
        ax2.set_ylabel(r"Bell CHSH $S_{\max}$")
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close(fig)

    return records


def run_cavity_memory_benchmark(
    N: int,
    gamma2_values: List[float],
    delay_steps_values: List[int],
    csv_path: Path,
    plot_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, object]], List[Tuple[float, float, float]]]:
    base_cfg = DIRM3DSuiteConfig(N=N)
    T_optical = 2.0 * np.pi / base_cfg.omega_0
    records = []
    s_grid = np.zeros((len(gamma2_values), len(delay_steps_values)), dtype=np.float64)
    crit_summary = []

    for g_idx, g2 in enumerate(gamma2_values):
        q_cav = base_cfg.omega_0 / g2
        cfg = replace(base_cfg, gamma_2=g2)
        engine = DIRM3DHybridEngine(cfg)
        delay_res = engine.run_two_hopfion_bell_sweep(delay_steps_list=delay_steps_values)

        delays_t = np.array([d * cfg.dt for d in delay_steps_values])
        s_row = np.array([float(delay_res[d]["bell_S_max"]) for d in delay_steps_values])
        s_grid[g_idx, :] = s_row

        dt_crit = 0.0
        for i in range(len(s_row) - 1):
            if s_row[i] >= 2.0 and s_row[i + 1] < 2.0:
                frac = (s_row[i] - 2.0) / (s_row[i] - s_row[i + 1] + 1e-12)
                dt_crit = float(delays_t[i] + frac * (delays_t[i + 1] - delays_t[i]))
                break
        if np.all(s_row >= 2.0):
            dt_crit = float(delays_t[-1])

        crit_summary.append((g2, q_cav, dt_crit / T_optical))
        for d_steps in delay_steps_values:
            dt_delay = d_steps * cfg.dt
            res = delay_res[d_steps]
            records.append({
                "gamma_2": round(g2, 5),
                "cavity_Q": round(q_cav, 2),
                "delay_steps": d_steps,
                "delay_over_T0": round(dt_delay / T_optical, 4),
                "bell_S_max": round(float(res["bell_S_max"]), 5),
                "bell_violated": bool(res["bell_violated"]),
                "herald_click_probability_P_herald": round(float(res["herald_click_probability_P_herald"]), 6),
            })

    _write_csv(csv_path, records)

    if plot_path is not None and HAS_MPL and len(gamma2_values) > 1 and len(delay_steps_values) > 1:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        delays_cycles = np.array([d * base_cfg.dt / T_optical for d in delay_steps_values])
        X_m, Y_m = np.meshgrid(delays_cycles, np.array(gamma2_values))
        fig, ax = plt.subplots(figsize=(8.6, 5.6))
        im = ax.pcolormesh(X_m, Y_m, s_grid, shading="auto", cmap="viridis")
        plt.colorbar(im, ax=ax, label=r"Bell CHSH $S_{\max}$")
        ax.set_yscale("log")
        ax.set_xlabel(r"Normalized Delay $\Delta t_{\mathrm{delay}} / T_0$")
        ax.set_ylabel(r"Bloch Dephasing $\gamma_2$")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close(fig)

    return records, crit_summary


# =============================================================================
# 6. Mathematical & Null-Control Gate (No Hardcoded Unverified Physics Claims)
# =============================================================================

def verify_synthetic_circular_polarization_control() -> Dict[str, float]:
    N = 16
    L = 2.0 * np.pi
    dx = L / N
    dV = dx ** 3
    w0 = 2.5
    T = 8.0 * (2.0 * np.pi / w0)
    steps = 400
    dt = T / steps

    x = xp.linspace(0, L, N, endpoint=False)
    _, _, Z = xp.meshgrid(x, x, x, indexing="ij")
    mask = xp.ones_like(Z)

    E_pos_x_rcp = xp.zeros_like(Z, dtype=xp.complex128)
    E_pos_y_rcp = xp.zeros_like(Z, dtype=xp.complex128)
    E_pos_x_lcp = xp.zeros_like(Z, dtype=xp.complex128)
    E_pos_y_lcp = xp.zeros_like(Z, dtype=xp.complex128)

    for s in range(steps):
        t = s * dt
        phasor = np.exp(1j * w0 * t) * dt
        E_pos_x_rcp += xp.cos(Z - w0 * t) * phasor
        E_pos_y_rcp += xp.sin(Z - w0 * t) * phasor
        E_pos_x_lcp += xp.cos(Z - w0 * t) * phasor
        E_pos_y_lcp += -xp.sin(Z - w0 * t) * phasor

    m_rcp = decompose_spatiotemporal_circular_wavepacket(E_pos_x_rcp, E_pos_y_rcp, mask, dV)
    m_lcp = decompose_spatiotemporal_circular_wavepacket(E_pos_x_lcp, E_pos_y_lcp, mask, dV)

    pR_rcp = float(np.abs(m_rcp["pol_vec"][0]) ** 2)
    pL_rcp = float(np.abs(m_rcp["pol_vec"][1]) ** 2)
    pR_lcp = float(np.abs(m_lcp["pol_vec"][0]) ** 2)
    pL_lcp = float(np.abs(m_lcp["pol_vec"][1]) ** 2)

    assert pR_rcp > 0.999 and pL_rcp < 1e-4
    assert pL_lcp > 0.999 and pR_lcp < 1e-4
    return {"rcp_pR": round(pR_rcp, 6), "lcp_pL": round(pL_lcp, 6)}


def verify_orthogonal_spatial_mode_partial_trace_control() -> float:
    """
    Reproduces the v3 spatial-mode counterexample:
    Two orthogonal spatial modes psi_L != psi_R with identical polarization R
    yield reduced path density matrix I/2 (trace distance 0.5 from |+><+|).
    """
    N = 12
    dV = 1.0
    psi_L = xp.zeros((N, N, N), dtype=xp.complex128)
    psi_R = xp.zeros((N, N, N), dtype=xp.complex128)
    psi_L[2, 2, 2] = 1.0
    psi_R[9, 9, 9] = 1.0

    mode_L = {"pol_vec": np.array([1.0, 0.0], dtype=np.complex128), "psi_R": psi_L, "psi_L": xp.zeros_like(psi_L)}
    mode_R = {"pol_vec": np.array([1.0, 0.0], dtype=np.complex128), "psi_R": psi_R, "psi_L": xp.zeros_like(psi_R)}

    n_bar = 50.0
    rho_6x6, _ = build_spatiotemporal_branch_density_matrix(
        mode_L=mode_L, mode_R=mode_R, n_bar_L=n_bar, n_bar_R=n_bar, soliton_overlap_vis=1.0, dV=dV
    )
    rho_path = np.trace(rho_6x6.reshape(2, 3, 2, 3), axis1=1, axis2=3)
    plus_state = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    svals = np.linalg.svd(rho_path - plus_state, compute_uv=False)
    trace_dist = float(0.5 * np.sum(svals))
    expected_td = 0.5 * (n_bar / (1.0 + n_bar))
    assert abs(trace_dist - expected_td) < 1e-9, f"Expected trace distance {expected_td}, got {trace_dist}"
    return trace_dist


def verify_herald_attenuation_sensitivity_control() -> Tuple[float, float]:
    """Verifies that attenuating field amplitude by 1e-3 scales P_herald by ~1e-6."""
    N = 8
    dV = 1.0
    f1 = xp.ones((3, N, N, N), dtype=xp.complex128) / np.sqrt(3.0 * (N ** 3))
    f2 = 1e-3 * f1
    basis = [("L", "L"), ("L", "R"), ("R", "L"), ("R", "R")]
    amps = {b: 0.5 for b in basis}

    _, p1 = compute_attenuation_sensitive_herald({b: f1 for b in basis}, amps, omega_0=2.65, detector_efficiency=0.85, dV=dV)
    _, p2 = compute_attenuation_sensitive_herald({b: f2 for b in basis}, amps, omega_0=2.65, detector_efficiency=0.85, dV=dV)
    ratio = p2 / max(p1, 1e-30)
    assert ratio < 1e-5, f"Herald score was attenuation-invariant: p1={p1}, p2={p2}"
    return p1, p2


def run_verification_checks(quick: bool = True) -> Dict[str, bool]:
    N_test = 24 if quick else 48
    dt_test = 0.016 if quick else 0.008

    # Control 1: Plane-wave RCP/LCP helicity discrimination
    verify_synthetic_circular_polarization_control()

    # Control 2: Orthogonal spatial mode partial trace (trace distance 0.5 from |+><+|)
    verify_orthogonal_spatial_mode_partial_trace_control()

    # Control 3: Coherent Poisson unconditional vs conditional probabilities
    w = coherent_poisson_weights(1.0)
    assert abs(w["P1_uncond"] - np.exp(-1.0)) < 1e-12
    assert abs(w["P1_cond_01"] - 0.5) < 1e-12

    # Control 4: Herald click probability scales physically with field attenuation
    verify_herald_attenuation_sensitivity_control()

    # Control 5: Zero-coupling vacuum state & ZeroEmissionEventError guards
    cfg_null_g = DIRM3DSuiteConfig(N=N_test, dt=dt_test, g_em=0.0, steps_per_hopfion=30)
    eng_null_g = DIRM3DHybridEngine(cfg_null_g)
    res_null_g = eng_null_g.run_single_hopfion_tomography(postselect_single_photon=False)
    assert res_null_g["P1_unconditional_poisson"] < 1e-12
    assert res_null_g["negativity"] < 1e-12
    try:
        eng_null_g.run_single_hopfion_tomography(postselect_single_photon=True)
        raise AssertionError("Expected ZeroEmissionEventError on 1ph postselect")
    except ZeroEmissionEventError:
        pass
    try:
        eng_null_g.run_two_hopfion_bell_sweep(
            delay_steps_list=[4], stage1_fields=res_null_g["_stage1_fields"], allow_zero_herald_unconditional=False
        )
        raise AssertionError("Expected ZeroEmissionEventError on 2-Hopfion herald")
    except ZeroEmissionEventError:
        pass

    # Control 6: True identical-branch symmetry (path_sep = 0 -> Negativity == 0)
    cfg_null_d = DIRM3DSuiteConfig(N=N_test, dt=dt_test, path_sep=0.0, steps_per_hopfion=30)
    res_null_d = DIRM3DHybridEngine(cfg_null_d).run_single_hopfion_tomography(postselect_single_photon=False)
    assert res_null_d["negativity"] < 1e-12

    # Control 7: Density matrix Hermiticity, unit trace, PSD & exact two-qubit negativity identity
    cfg_act = DIRM3DSuiteConfig(N=N_test, dt=dt_test, steps_per_hopfion=40, delay_steps=4)
    res_act = DIRM3DHybridEngine(cfg_act).run_single_hopfion_tomography(postselect_single_photon=False)
    rho_6 = res_act["rho_joint"]
    assert np.allclose(rho_6, rho_6.conj().T, atol=1e-12)
    assert abs(np.trace(rho_6) - 1.0) < 1e-12
    assert np.min(np.linalg.eigvalsh(rho_6)) >= -1e-12
    assert abs(
        res_act["conditional_1ph_negativity"] - abs(min(0.0, res_act["conditional_1ph_min_ppt"]))
    ) < 1e-12

    return {
        "synthetic_rcp_lcp_helicity_control": True,
        "orthogonal_spatial_mode_partial_trace_control": True,
        "poisson_unconditional_vs_conditional_control": True,
        "herald_attenuation_sensitivity_control": True,
        "zero_emission_1ph_and_2hopfion_guards": True,
        "true_identical_branch_symmetry_control": True,
        "density_matrix_psd_and_ppt_identity": True,
    }


def test_dirm3d_v4_controls():
    assert all(run_verification_checks(quick=True).values())


# =============================================================================
# 7. Complete CLI Entrypoint (All 6 Subcommands)
# =============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="dirm3d_tem_entanglement_suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tomo = sub.add_parser("tomography")
    p_tomo.add_argument("--N", type=int, default=48)
    p_tomo.add_argument("--vz", type=float, default=1.256)
    p_tomo.add_argument("--postselect-1ph", action="store_true")
    p_tomo.add_argument("--json-out", type=Path, default=None)

    p_conv = sub.add_parser("convergence")
    p_conv.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 96])
    p_conv.add_argument("--velocities", type=float, nargs="+", default=[0.8, 1.256, 1.738, 2.6, 3.8])
    p_conv.add_argument("--csv-out", type=Path, default=Path("dirm3d_lattice_decoherence_sweep.csv"))

    p_cher = sub.add_parser("cherenkov")
    p_cher.add_argument("--N", type=int, default=48)
    p_cher.add_argument("--velocities", type=float, nargs="+", default=[0.75, 0.95, 1.15, 1.256, 1.45, 1.738, 2.05])
    p_cher.add_argument("--out-prefix", type=str, default="dirm3d_cherenkov_threshold")

    p_cav = sub.add_parser("cavity")
    p_cav.add_argument("--N", type=int, default=48)
    p_cav.add_argument("--gamma2", type=float, nargs="+", default=[0.010, 0.0265, 0.070, 0.180])
    p_cav.add_argument("--delays", type=int, nargs="+", default=[0, 40, 100, 180, 280])
    p_cav.add_argument("--out-prefix", type=str, default="dirm3d_cavity_memory")

    p_ghost = sub.add_parser("ghost")
    p_ghost.add_argument("--N", type=int, default=48)
    p_ghost.add_argument("--recoil-modes", type=int, default=9)
    p_ghost.add_argument("--out-prefix", type=str, default="dirm3d_bremsstrahlung_ghost")

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--quick", action="store_true")

    args = parser.parse_args(argv)
    t0 = time.perf_counter()

    if args.command == "tomography":
        cfg = DIRM3DSuiteConfig(N=args.N, v_z=args.vz)
        res = DIRM3DHybridEngine(cfg).run_single_hopfion_tomography(
            postselect_single_photon=args.postselect_1ph
        )
        out = {k: v for k, v in res.items() if not k.startswith("_") and not isinstance(v, np.ndarray)}
        out["backend"] = "CuPy (GPU)" if USING_GPU else "NumPy (CPU)"
        out["N"] = args.N
        out["pi_invariants"] = cfg.pi_invariants()
        print(json.dumps(out, indent=2))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(out, indent=2) + "\n")
        return 0

    if args.command == "convergence":
        run_convergence_benchmark(args.resolutions, args.velocities, args.csv_out)
        return 0

    if args.command == "cherenkov":
        run_cherenkov_benchmark(args.N, args.velocities, Path(f"{args.out_prefix}.csv"), Path(f"{args.out_prefix}.png"))
        return 0

    if args.command == "cavity":
        run_cavity_memory_benchmark(args.N, args.gamma2, args.delays, Path(f"{args.out_prefix}.csv"), Path(f"{args.out_prefix}.png"))
        return 0

    if args.command == "ghost":
        cfg = BremsstrahlungGhostConfig(N=args.N, n_recoil_modes=args.recoil_modes)
        res = DIRM3DBremsstrahlungGhostImaging(cfg).run_ghost_imaging_experiment(
            plot_path=Path(f"{args.out_prefix}.png")
        )
        Path(f"{args.out_prefix}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "verify":
        checks = run_verification_checks(quick=args.quick)
        print(f"ALL 7 MATHEMATICAL & NULL-CONTROL CHECKS PASSED ({time.perf_counter() - t0:.2f}s):")
        for k, v in checks.items():
            print(f"  [PASS] {k}: {v}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
