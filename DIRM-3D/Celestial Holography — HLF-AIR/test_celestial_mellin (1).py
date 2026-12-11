"""
Comprehensive pytest reproducibility and unit test suite for CelestialMellinProjector.
Verifies every bug fix, analytic continuation identity, soft-pole residue theorem,
spin-1/spin-2 helicity projection, multi-shell extrapolation, and 4D extraction accuracy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.celestial_mellin import CelestialMellinProjector
from src.celestial_mellin_original import CelestialMellinProjector as OrigProjector


def test_stereographic_null_vector_identity():
    """Verify exact Pasterski-Shao-Strominger null-vector stereographic map."""
    proj = CelestialMellinProjector((32, 32, 32), dx=1.0, dt=0.25, R_det=8.0, n_sky_points=256)
    z, zb = proj.z, proj.z_bar
    denom = 1.0 + z * zb
    nx_from_z = np.real((z + zb) / denom)
    ny_from_z = np.real(-1j * (z - zb) / denom)
    nz_from_z = np.real((z * zb - 1.0) / denom)
    np.testing.assert_allclose(nx_from_z, proj.unit_vecs[:, 0], atol=1e-13)
    np.testing.assert_allclose(ny_from_z, proj.unit_vecs[:, 1], atol=1e-13)
    np.testing.assert_allclose(nz_from_z, proj.unit_vecs[:, 2], atol=1e-13)


def test_helicity_basis_orthonormality():
    """Verify (r_hat, e_theta, e_phi) and complex null helicity basis e_+/- identities."""
    proj = CelestialMellinProjector((32, 32, 32), dx=1.0, dt=0.25, R_det=8.0, n_sky_points=128)
    # Right-handedness: r_hat x e_theta = e_phi
    cross = np.cross(proj.unit_vecs, proj.e_theta)
    np.testing.assert_allclose(cross, proj.e_phi, atol=1e-14)
    # Null helicity relations: e_+ . e_+ = 0, e_+ . e_- = 1, e_+ . r_hat = 0
    np.testing.assert_allclose(np.sum(proj.e_plus * proj.e_plus, axis=1), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(proj.e_plus * proj.e_minus, axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(proj.e_plus * proj.unit_vecs, axis=1), 0.0, atol=1e-14)


def test_detector_radius_bounds_validation():
    """Ensure R_det exceeding actual box boundary raises ValueError explicitly."""
    # For N=64, dx=0.5, node centering gives x in [-16.0, +15.5], so R_det=15.7 must fail!
    with pytest.raises(ValueError, match="exceeds safe inscribed radius"):
        CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.25, R_det=15.7, interpolation_order=1)
    # For tricubic (margin 2*dx = 1.0), R_det=14.6 must fail while R_det=14.0 succeeds
    with pytest.raises(ValueError, match="exceeds safe inscribed radius"):
        CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.25, R_det=14.6, interpolation_order=3)
    p = CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.25, R_det=14.0, interpolation_order=3)
    assert p.R_det == 14.0


def test_complex_helicity_support_and_original_regression():
    """Fixed pipeline handles complex Psi_+/- seamlessly while original rfft raises TypeError."""
    p_orig = OrigProjector((32, 32, 32), dx=0.5, dt=0.25, R_det=6.0, n_sky_points=64)
    p_fix = CelestialMellinProjector((32, 32, 32), dx=0.5, dt=0.25, R_det=6.0, n_sky_points=64)
    t = np.arange(128) * 0.25
    u = t[:, None] - 6.0
    env = np.exp(-((u - 4.0) ** 2) / 4.0)
    psi_plus = env * np.exp(2.0j * u) * np.ones((1, 64))
    psi_minus = np.conj(psi_plus)

    with pytest.raises(TypeError):
        p_orig.compute_mellin_amplitude(psi_plus, np.array([1.0 + 1j]))

    A_p, _, _ = p_fix.compute_mellin_amplitude(psi_plus, np.array([1.0 + 8.0j]), uv_cutoff_fraction=None)
    A_m, _, _ = p_fix.compute_mellin_amplitude(psi_minus, np.array([1.0 + 8.0j]), uv_cutoff_fraction=None)
    # Positive-frequency mode exp(+2iu) has huge peak at omega=+2, whereas exp(-2iu) is suppressed at omega>0!
    assert np.max(np.abs(A_p)) > 100.0 * np.max(np.abs(A_m))


def test_exact_displacement_memory_soft_residues_analytic_and_contour():
    """Verify exact recovery of Delta=1, Delta=0, and Delta=-1 soft residues for a memory step."""
    proj = CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.25, R_det=12.0, n_sky_points=64)
    t = np.arange(128) * 0.25
    u = t[:, None] - 12.0
    u0, tau = 4.0, 1.0
    ang = np.sin(proj.theta) * np.cos(proj.phi)
    psi = 0.5 * (1.0 + np.tanh((u - u0) / tau)) * ang[None, :]

    r0_an = proj.extract_soft_residue(psi, k_pole=0, method="analytic")
    r0_co = proj.extract_soft_residue(psi, k_pole=0, method="contour")
    r1_an = proj.extract_soft_residue(psi, k_pole=1, method="analytic")
    r1_co = proj.extract_soft_residue(psi, k_pole=1, method="contour")
    r2_an = proj.extract_soft_residue(psi, k_pole=2, method="analytic")

    np.testing.assert_allclose(r0_an, -1j * ang, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r0_co, -1j * ang, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r1_an, -u0 * ang, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r1_co, -u0 * ang, rtol=1e-11, atol=1e-12)
    expected_r2 = 1j * (0.5 * u0**2 + (np.pi**2) * (tau**2) / 24.0) * ang
    np.testing.assert_allclose(r2_an, expected_r2, rtol=1e-10, atol=1e-11)


def test_zero_memory_gaussian_subleading_residue_and_principal_series():
    """Verify exact Delta=1 vanishing and Delta=0 residue for a zero-memory Gaussian pulse."""
    proj = CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.25, R_det=12.0, n_sky_points=64)
    t = np.arange(128) * 0.25
    u = t[:, None] - 12.0
    u0, sigma = 6.0, 1.5
    psi = np.exp(-0.5 * ((u - u0) / sigma) ** 2) * np.ones((1, 64))

    r0 = proj.extract_soft_residue(psi, k_pole=0, method="analytic")
    r1_an = proj.extract_soft_residue(psi, k_pole=1, method="analytic")
    r1_co = proj.extract_soft_residue(psi, k_pole=1, method="contour")

    np.testing.assert_allclose(r0, 0.0, atol=1e-12)
    exact_r1 = np.sqrt(2.0 * np.pi) * sigma
    np.testing.assert_allclose(r1_an, exact_r1, rtol=1e-12)
    np.testing.assert_allclose(r1_co, exact_r1, rtol=1e-12)


def test_multishell_richardson_extrapolation_eliminates_nearfield():
    """Verify 3-shell extrapolation cancels both O(1/R) and O(1/R^2) near-field terms exactly."""
    proj = CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.2, R_det=12.0, n_sky_points=64)
    t = np.arange(160) * 0.2
    radii = [8.0, 11.0, 14.0]
    f_inf = lambda u: np.exp(-0.5 * ((u - 8.0) / 1.5) ** 2) * (-((u - 8.0) / 2.25))
    f_1 = lambda u: np.exp(-0.5 * ((u - 8.0) / 1.5) ** 2)
    f_2 = lambda u: np.exp(-0.5 * ((u - 8.0) / 1.5) ** 2) * np.cos(u)

    shells = []
    for R in radii:
        u = t[:, None] - R
        wf = (f_inf(u) + f_1(u) / R + f_2(u) / (R**2)) * np.ones((1, 64))
        shells.append(wf)

    u_c, psi_ext = proj.extrapolate_asymptotic_multishell(shells, radii)
    exact = f_inf(u_c)[:, None] * np.ones((1, 64))
    rel_err = np.linalg.norm(psi_ext - exact) / np.linalg.norm(exact)
    assert rel_err < 1e-6


def test_4d_complex_scalar_extraction_and_tricubic_accuracy():
    """Verify complex 4D field extraction preserves imaginary part and tricubic beats trilinear."""
    proj = CelestialMellinProjector((40, 40, 40), dx=0.5, dt=0.25, R_det=6.0, n_sky_points=128, interpolation_order=3)
    X, Y, Z = np.meshgrid(proj.x_axis, proj.y_axis, proj.z_axis, indexing="ij")
    R = np.sqrt(X**2 + Y**2 + Z**2) + 1e-12
    # Complex outgoing wave (1 + 0.5j) * exp(-(R - 6)^2 / 4) / R
    field_4d = np.zeros((3, 40, 40, 40), dtype=np.complex128)
    for n in range(3):
        field_4d[n] = (n * (1.0 + 0.5j)) * np.exp(-((R - 6.0) ** 2) / 4.0) / np.maximum(R, 0.5)

    psi_lin = proj.extract_asymptotic_waveform(field_4d, subtract_static_bg=False, order=1)
    psi_cub = proj.extract_asymptotic_waveform(field_4d, subtract_static_bg=False, order=3)
    exact = np.array([n * (1.0 + 0.5j) for n in range(3)])[:, None] * np.ones((1, 128))

    assert np.iscomplexobj(psi_cub)
    err_lin = np.linalg.norm(psi_lin - exact) / np.linalg.norm(exact)
    err_cub = np.linalg.norm(psi_cub - exact) / np.linalg.norm(exact)
    assert err_cub < 0.05 * err_lin
    assert err_cub < 1e-3

    # Verify O(dx^4) refinement by halving dx -> ~16x error drop
    proj2 = CelestialMellinProjector((80, 80, 80), dx=0.25, dt=0.25, R_det=6.0, n_sky_points=128, interpolation_order=3)
    X2, Y2, Z2 = np.meshgrid(proj2.x_axis, proj2.y_axis, proj2.z_axis, indexing="ij")
    R2 = np.sqrt(X2**2 + Y2**2 + Z2**2) + 1e-12
    f2 = np.zeros((2, 80, 80, 80), dtype=np.complex128)
    f2[1] = (1.0 + 0.5j) * np.exp(-((R2 - 6.0) ** 2) / 4.0) / np.maximum(R2, 0.5)
    psi_cub2 = proj2.extract_asymptotic_waveform(f2, subtract_static_bg=False, order=3)
    exact2 = np.array([0.0, 1.0 + 0.5j])[:, None] * np.ones((1, 128))
    err_cub2 = np.linalg.norm(psi_cub2 - exact2) / np.linalg.norm(exact2)
    assert err_cub / err_cub2 > 14.0  # Theoretical 2^4 = 16x!


def test_tensor_spin2_projection():
    """Verify spin-2 metric shear projection extracts h_+ +/- i h_x accurately."""
    proj = CelestialMellinProjector((32, 32, 32), dx=1.0, dt=0.25, R_det=8.0, n_sky_points=64)
    # Construct pure plus-polarized transverse traceless tensor: h = e_theta (x) e_theta - e_phi (x) e_phi
    h_tt = np.einsum("si,sj->sij", proj.e_theta, proj.e_theta) - np.einsum("si,sj->sij", proj.e_phi, proj.e_phi)
    h_shell = h_tt[None, :, :, :]  # Nt = 1
    out = proj.project_tensor_on_shell(h_shell)
    np.testing.assert_allclose(out["h_plus"], 1.0, atol=1e-14)
    np.testing.assert_allclose(out["h_cross"], 0.0, atol=1e-14)
    np.testing.assert_allclose(out["psi_plus2"], 1.0 + 0j, atol=1e-14)
    np.testing.assert_allclose(out["psi_minus2"], 1.0 + 0j, atol=1e-14)


def test_sl2c_lorentz_covariance_all_seven_spins():
    """Verify SL(2,C) off-axis boost + rotation covariance across J in {-2,-1,-1/2,0,+1/2,+1,+2}."""
    proj = CelestialMellinProjector((48, 48, 48), dx=0.5, dt=0.2, R_det=10.0, n_sky_points=384)
    v_diag = 0.32 * np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    M = proj.sl2c_rotation_matrix(np.array([1.0, 1.0, 1.0]), 0.6) @ proj.sl2c_boost_matrix(v_diag)
    M_inv = np.linalg.inv(M)
    deltas = 1.0 + 1j * np.array([0.0, 1.0, 3.0])

    pb = proj.mobius_transform(M_inv, proj.theta, proj.phi)
    fwd = proj.mobius_transform(M, pb["theta_p"], pb["phi_p"])
    om = fwd["omega_factor"]
    us = fwd["u_spinor"]

    def _eval_rest(J, th, ph):
        st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
        n = np.column_stack([st * cp, st * sp, ct])
        et = np.column_stack([ct * cp, ct * sp, -st])
        ep = np.column_stack([-sp, cp, np.zeros_like(ph)])
        e_p = (et + 1j * ep) / np.sqrt(2.0)
        e_m = (et - 1j * ep) / np.sqrt(2.0)
        xi = proj._spinor_frame(th, ph)
        chi = np.array([0.8 + 0.2j, 0.5 - 0.3j])
        H = np.diag([1.0, -0.4, -0.6])
        if J == 0.0:
            ang = 1.0 + 0.6 * n[:, 0] + 0.4 * n[:, 2]
        elif J == 1.0:
            ang = e_p @ np.array([1.0, 0.5, 0.7])
        elif J == -1.0:
            ang = e_m @ np.array([1.0, 0.5, 0.7])
        elif J == 2.0:
            ang = np.einsum("si,ij,sj->s", e_p, H, e_p)
        elif J == -2.0:
            ang = np.einsum("si,ij,sj->s", e_m, H, e_m)
        elif J == 0.5:
            ang = np.conj(xi) @ chi
        else:
            ang = xi @ chi
        return np.outer(np.exp(-0.05 * deltas**2), ang)

    for J_true in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
        A_r = _eval_rest(J_true, proj.theta, proj.phi)
        A_r_pb = _eval_rest(J_true, pb["theta_p"], pb["phi_p"])
        A_b = np.exp(np.outer(deltas, np.log(om))) * (us ** (2.0 * J_true))[None, :] * A_r_pb
        res = proj.test_lorentz_covariance(A_r, A_b, deltas, M)
        assert res["best_spin_ir"] == J_true
        assert res["ir_residuals"][J_true] < 2e-3
        runner_up = sorted(res["ir_residuals"].values())[1]
        assert runner_up > 200.0 * res["ir_residuals"][J_true]


def test_hopfion_whitehead_topological_charge():
    """Verify 3D Whitehead helicity Hopf charge Q_H for (p,q) = (1,1), (1,-1), (2,1)."""
    from src.dirm3d_hopfion import compute_hopf_charge, hopfion_spinor_and_field

    N = 64
    dx = 0.5
    ax = (np.arange(N) - N / 2) * dx
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    n_p1, _, _, _ = hopfion_spinor_and_field(X, Y, Z, r0=2.2, p=1, q=1)
    n_m1, _, _, _ = hopfion_spinor_and_field(X, Y, Z, r0=2.2, p=1, q=-1)
    n_p2, _, _, _ = hopfion_spinor_and_field(X, Y, Z, r0=2.2, p=2, q=1)

    q_p1, _ = compute_hopf_charge(n_p1, dx)
    q_m1, _ = compute_hopf_charge(n_m1, dx)
    q_p2, _ = compute_hopf_charge(n_p2, dx)

    assert 0.90 < q_p1 < 1.02
    np.testing.assert_allclose(q_m1, -q_p1, rtol=1e-12)
    assert 1.75 < q_p2 < 2.05


def test_radiated_angular_momentum_z_rotating_quadrupole():
    """Verify exact Bondi-Sachs angular momentum flux omega * Jz / E ~ +2 for spin-2 quadrupole."""
    from src.dirm3d_hopfion import compute_radiated_angular_momentum_z

    proj = CelestialMellinProjector((48, 48, 48), dx=0.5, dt=0.2, R_det=10.0, n_sky_points=256)
    u = np.linspace(0.0, 20.0, 101)
    omega = 1.5
    env = np.exp(-0.5 * ((u - 10.0) / 2.5) ** 2)
    H = np.zeros((len(u), proj.n_sky, 3, 3))
    H[:, :, 0, 0] = (env * np.cos(omega * u))[:, None]
    H[:, :, 1, 1] = -(env * np.cos(omega * u))[:, None]
    H[:, :, 0, 1] = H[:, :, 1, 0] = (env * np.sin(omega * u))[:, None]
    psi2 = proj.project_tensor_on_shell(H)["psi_plus2"]

    dpsi_du = np.gradient(psi2, u[1] - u[0], axis=0)
    E_rad = float(np.trapezoid((np.abs(dpsi_du) ** 2) @ proj.d_omega_sky, u))
    Jz_rad = compute_radiated_angular_momentum_z(proj, psi2, u, spin_s=2)
    ratio = omega * Jz_rad / E_rad
    # Exact analytical Parseval ratio for Gaussian-enveloped rotating quadrupole:
    # E_rad propto (omega^2 + 1/(2*sigma^2)), Jz_rad propto 2*omega => omega*Jz/E = 2 / (1 + 1/(2*omega^2*sigma^2))
    exact_ratio = 2.0 / (1.0 + 1.0 / (2.0 * (omega**2) * (2.5**2)))
    assert abs(ratio - exact_ratio) < 0.02


def test_w1inf_soft_pole_tower_uv_invariance():
    """Verify w_{1+infinity} soft poles Delta in {1, 0, -1, -2} are invariant to UV cutoff shifts."""
    proj = CelestialMellinProjector((64, 64, 64), dx=0.5, dt=0.2, R_det=12.0, n_sky_points=64)
    u = np.arange(140) * 0.2 - 4.0
    ang = np.sin(proj.theta) ** 2 * np.exp(2j * proj.phi)
    psi = (0.5 * (1.0 + np.tanh((u - 8.0) / 1.5)) + 0.4 * np.exp(-0.5 * ((u - 6.0) / 1.2) ** 2))[:, None] * ang[None, :]

    for k_pole in (0, 1, 2, 3):
        delta_p = 1 - k_pole
        res_an = proj.extract_soft_residue(psi, k_pole=k_pole, method="analytic", memory_aware=True, u_grid=u)
        eps = 1e-4
        ang_c = 2.0 * np.pi * np.arange(16) / 16
        d_c = float(delta_p) + eps * np.exp(1j * ang_c)
        for uv_frac in (0.12, 0.28):
            A_c, _, _ = proj.compute_mellin_amplitude(psi, d_c, uv_cutoff_fraction=uv_frac, memory_aware=True, u_grid=u)
            res_ct = np.mean((d_c - float(delta_p))[:, None] * A_c, axis=0)
            rel_err = np.linalg.norm(res_ct - res_an) / (np.linalg.norm(res_an) + 1e-30)
            assert rel_err < 1e-11


# =====================================================================
# Phase 3 Tests: Faddeev-Skyrme, Nonlinear Christodoulou Memory & Collinear OPE
# =====================================================================


def test_faddeev_skyrme_discrete_gradient_exact():
    """Verify exact analytical discrete variation f = -P_{T_n S^2} dV_FS/dn against central finite differences."""
    from src.dirm3d_hopfion import (
        _fs_coercive_force_and_stress,
        compute_faddeev_skyrme_energy,
        hopfion_spinor_and_field,
    )

    N, dx = 16, 0.5
    ax = (np.arange(N) - 0.5 * (N - 1)) * dx
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    n, _, _, _ = hopfion_spinor_and_field(X, Y, Z, p=1, q=1, r0=2.0)
    v = np.zeros_like(n)
    f = np.zeros_like(n)
    dummy = np.zeros((N, N, N), dtype=np.float64)
    kappa4, m_pi = 3.5, 0.25
    m_pi2 = m_pi * m_pi
    _fs_coercive_force_and_stress(
        n, v, f, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dx, kappa4, m_pi2, 0.0, dummy, False,
    )
    E_tot0 = compute_faddeev_skyrme_energy(n, v, dx, kappa4, m_pi)["E_tot"]

    rng = np.random.default_rng(7)
    eps = 1e-4
    max_rel = 0.0
    for _ in range(10):
        i, j, k = [int(rng.integers(3, N - 3)) for _ in range(3)]
        # Perturb along a random tangent vector u orthogonal to n[:, i, j, k]
        n_loc = n[:, i, j, k]
        u = rng.normal(size=3)
        u -= np.dot(u, n_loc) * n_loc
        u /= np.linalg.norm(u)
        n_p = n.copy()
        n_p[:, i, j, k] = n_loc + eps * u
        n_m = n.copy()
        n_m[:, i, j, k] = n_loc - eps * u
        Ep = compute_faddeev_skyrme_energy(n_p, v, dx, kappa4, m_pi)["E_tot"]
        Em = compute_faddeev_skyrme_energy(n_m, v, dx, kappa4, m_pi)["E_tot"]
        fd_force = -(Ep - Em) / (2.0 * eps * dx**3)
        an_force = float(np.dot(f[:, i, j, k], u))
        rel = abs(fd_force - an_force) / (float(np.linalg.norm(f[:, i, j, k])) + 1e-8)
        max_rel = max(max_rel, rel)
    assert E_tot0 > 0.0
    assert max_rel < 1e-7


def test_symplectic_geodesic_verlet_energy_and_hopf_conservation():
    """Verify S^2 norm, discrete energy conservation, and Q_H lock under Symplectic Geodesic Verlet."""
    from src.dirm3d_hopfion import (
        _fs_coercive_force_and_stress,
        _fs_geodesic_drift,
        _fs_second_half_kick,
        compute_faddeev_skyrme_energy,
        compute_hopf_charge,
        hopfion_spinor_and_field,
    )

    N, dx = 36, 0.45
    ax = (np.arange(N) - 0.5 * (N - 1)) * dx
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    n, _, _, _ = hopfion_spinor_and_field(X, Y, Z, p=1, q=1, r0=2.2)
    v = np.zeros_like(n)
    f = np.zeros_like(n)
    dummy = np.zeros((N, N, N), dtype=np.float64)
    kappa4, m_pi = 4.0, 0.25
    m_pi2 = m_pi * m_pi
    _fs_coercive_force_and_stress(
        n, v, f, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dx, kappa4, m_pi2, 0.0, dummy, False,
    )
    E0 = compute_faddeev_skyrme_energy(n, v, dx, kappa4, m_pi)["E_tot"]
    Q0, _ = compute_hopf_charge(n, dx)

    dt_sub = 0.025
    for _ in range(32):
        _fs_geodesic_drift(n, v, f, dt_sub)
        _fs_coercive_force_and_stress(
            n, v, f, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dx, kappa4, m_pi2, 0.0, dummy, False,
        )
        _fs_second_half_kick(n, v, f, dt_sub, 0.0)

    E1 = compute_faddeev_skyrme_energy(n, v, dx, kappa4, m_pi)["E_tot"]
    rel_dE = abs(E1 - E0) / E0
    norm_err = float(np.max(np.abs(np.sum(n * n, axis=0) - 1.0)))
    Q1, _ = compute_hopf_charge(n, dx)
    assert norm_err < 1e-13
    assert rel_dE < 2e-3
    assert abs(Q1 - Q0) / abs(Q0) < 0.06


def test_christodoulou_wiseman_will_kernel_sign_and_quadrupole_memory():
    """Verify CWW angular Green's integral sign, smoothness, and spin-2 polarization consistency."""
    from src.dirm3d_hopfion import christodoulou_wiseman_will_prediction

    proj = CelestialMellinProjector((48, 48, 48), dx=0.5, dt=0.2, R_det=10.0, n_sky_points=192)
    u = np.linspace(-4.0, 10.0, 71)
    # Anisotropic equatorial-beamed GW burst: dE/dOmega ~ sin^4(theta) * (1 + 0.5 cos(2 phi))
    env = np.exp(-0.5 * ((u - 3.0) / 1.2) ** 2)
    # Construct psi_lin such that |dpsi/du|^2 has quadrupole azimuthal modulation
    psi_lin = env[:, None] * (np.sin(proj.theta) ** 2 * (1.0 + 0.35 * np.cos(2.0 * proj.phi)))[None, :]
    dPsi_cww, dE_dOmega = christodoulou_wiseman_will_prediction(proj, psi_lin, u)

    assert np.all(np.isfinite(dPsi_cww))
    assert np.all(dE_dOmega >= 0.0)
    assert np.linalg.norm(dPsi_cww) > 0.0
    # Verify exact sign convention: isotropic dE/dOmega must produce ~0 spin-2 memory!
    psi_iso = env[:, None] * np.ones((1, proj.n_sky), dtype=np.complex128)
    dPsi_iso, _ = christodoulou_wiseman_will_prediction(proj, psi_iso, u)
    assert np.linalg.norm(dPsi_iso) / np.linalg.norm(dPsi_cww) < 0.05


def test_collinear_ring_ope_taylor_regularization():
    """Verify exact O(rho^2) regularization of perturbative collinear poles on smooth sky maps."""
    from experiments.exp10_collinear_celestial_ope_benchmark import (
        _build_collinear_rings,
        _build_sh_interpolator,
        _eval_sh_at_z,
    )

    proj = CelestialMellinProjector((48, 48, 48), dx=0.5, dt=0.2, R_det=10.0, n_sky_points=256)
    modes, pinv_Y = _build_sh_interpolator(proj, l_max=10)
    rho_grid = np.array([0.04, 0.08, 0.14, 0.22])
    base_idx, _, rings = _build_collinear_rings(proj, rho_grid, n_angles=12)

    # Smooth synthetic spin-2 sky map: Y_2^2 + 0.5 Y_3^1
    A = np.sin(proj.theta) ** 2 * np.exp(2j * proj.phi) + 0.5 * np.sin(proj.theta) * np.cos(proj.theta) * np.exp(1j * proj.phi)
    sh_A = pinv_Y @ A
    c2_vals = []
    g_vals = []
    a2_b = A[base_idx]
    for ring in rings:
        a1_r = _eval_sh_at_z(modes, sh_A, ring["z1_flat"]).reshape(ring["n_base"], ring["n_angles"])
        z12 = ring["z12_ring"]
        num_g = np.mean(a1_r * np.conj(a2_b)[:, None])
        den_g = np.sqrt(np.mean(np.abs(a1_r) ** 2) * np.mean(np.abs(a2_b) ** 2))
        g_vals.append(float(abs(num_g) / den_g))
        proj_ring = np.mean(np.conj(-(np.conj(z12) / z12))[None, :] * a1_r, axis=1) * a2_b
        c_eff = np.vdot(a2_b, proj_ring) / np.vdot(a2_b, a2_b)
        c2_vals.append(float(abs(c_eff)))

    slope = float(np.polyfit(np.log(rho_grid), np.log(c2_vals), 1)[0])
    assert 0.99 < g_vals[0] <= 1.0 + 1e-12
    assert g_vals[0] > g_vals[-1]
    assert 1.90 < slope < 2.10


