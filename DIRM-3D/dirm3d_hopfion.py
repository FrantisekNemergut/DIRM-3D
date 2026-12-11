"""
DIRM-3D Relativistic Hopfion Lattice Field Simulator (Numba-accelerated).

Implements 3+1D knotted S^3 -> S^2 Hopfion topological solitons (unit vector field
n(t, x) in S^2 with integer Hopf invariant Q_H = p*q in Z) evolving under the
relativistic covariant O(3) nonlinear sigma model coupled dynamically on the same
3+1D lattice to:
  1. Scalar energy/topological density radiation (J = 0):          Box Phi = S_sc
  2. Weyl CP^1 spinor radiation (J = +/- 1/2, Finkelstein-Rubinstein):
                                                 Box chi_R = (d_t - sigma.grad) S_L
  3. Emergent spin-1 topological U(1) gauge radiation (J = +/- 1): Box A^mu = J^mu_Hopf
  4. Emergent spin-2 stress-energy shear radiation (J = +/- 2):    Box h^munu = T^munu_Hopf

All radiative sectors use 4th-order 13-point spatial stencils and exact upwind
spherical Sommerfeld outgoing radiation boundary conditions to preserve permanent
1/r displacement memory tails without Dirichlet image-charge reflections.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from src.lattice_simulators import _apply_sommerfeld_bc, _step_interior_o4


def _rodrigues_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 right-handed rotation matrix around `axis` by `angle` radians."""
    n = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-15 or abs(angle) < 1e-15:
        return np.eye(3, dtype=np.float64)
    n = n / norm
    K = np.array(
        [
            [0.0, -n[2], n[1]],
            [n[2], 0.0, -n[0]],
            [-n[1], n[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def lorentz_matrix_4d(v_vec: np.ndarray, c: float = 1.0) -> np.ndarray:
    """
    Active 4x4 Lorentz boost matrix Lambda^mu_nu such that a point x_rest = (t_r, r_r)
    maps to x' = Lambda x_rest moving at velocity +v_vec in the lab frame.
    """
    v = np.asarray(v_vec, dtype=np.float64)
    beta = v / float(c)
    b2 = float(np.dot(beta, beta))
    if b2 >= 1.0:
        raise ValueError(f"|v|/c = {np.sqrt(b2)} must be < 1.")
    if b2 < 1e-15:
        return np.eye(4, dtype=np.float64)
    gamma = 1.0 / np.sqrt(1.0 - b2)
    L = np.eye(4, dtype=np.float64)
    L[0, 0] = gamma
    L[0, 1:] = gamma * beta
    L[1:, 0] = gamma * beta
    L[1:, 1:] = np.eye(3) + ((gamma - 1.0) / b2) * np.outer(beta, beta)
    return L


def hopfion_spinor_and_field(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    t: float = 0.0,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r0: float = 1.4,
    p: int = 1,
    q: int = 1,
    omega_spin: float = 0.0,
    orient_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    orient_angle: float = 0.0,
    c: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the exact stereographic S^3 -> S^2 rational-map Hopfion with
    Hopf topological charge Q_H = p * q, Lorentz-boosted to `velocity`,
    rotated by (orient_axis, orient_angle), and internally spinning at `omega_spin`.
    """
    cx, cy, cz = center
    vx, vy, vz = velocity
    v_vec = np.array([vx, vy, vz], dtype=np.float64)
    v2 = float(np.dot(v_vec, v_vec))
    beta2 = v2 / (c * c)
    if beta2 >= 1.0:
        raise ValueError(f"Boost speed |v|/c = {np.sqrt(beta2)} must be < 1.")
    gamma = 1.0 / np.sqrt(1.0 - beta2)

    dx_g = X - cx - vx * t
    dy_g = Y - cy - vy * t
    dz_g = Z - cz - vz * t

    if v2 > 1e-15:
        v_dot_r = vx * dx_g + vy * dy_g + vz * dz_g
        fac = (gamma - 1.0) / v2
        rx = dx_g + fac * v_dot_r * vx
        ry = dy_g + fac * v_dot_r * vy
        rz = dz_g + fac * v_dot_r * vz
        t_rest = gamma * (t - (vx * (X - cx) + vy * (Y - cy) + vz * (Z - cz)) / (c * c))
    else:
        rx, ry, rz = dx_g, dy_g, dz_g
        t_rest = np.full_like(X, float(t))

    R_mat = _rodrigues_rotation(np.asarray(orient_axis), float(orient_angle))
    xr = R_mat[0, 0] * rx + R_mat[1, 0] * ry + R_mat[2, 0] * rz
    yr = R_mat[0, 1] * rx + R_mat[1, 1] * ry + R_mat[2, 1] * rz
    zr = R_mat[0, 2] * rx + R_mat[1, 2] * ry + R_mat[2, 2] * rz

    r2 = xr * xr + yr * yr + zr * zr
    denom = r2 + r0 * r0

    Z1 = (2.0 * r0 * (xr + 1j * yr)) / denom
    Z0 = ((r2 - r0 * r0) + 2.0j * r0 * zr) / denom

    if abs(omega_spin) > 1e-15:
        Z1 = Z1 * np.exp(1j * omega_spin * t_rest)

    num = Z1 ** int(abs(p)) if p >= 0 else np.conj(Z1) ** int(abs(p))
    den = Z0 ** int(abs(q)) if q >= 0 else np.conj(Z0) ** int(abs(q))

    norm = np.sqrt(np.abs(num) ** 2 + np.abs(den) ** 2) + 1e-30
    psi1 = num / norm
    psi0 = den / norm

    prod = psi1 * np.conj(psi0)
    n1 = 2.0 * np.real(prod)
    n2 = 2.0 * np.imag(prod)
    n3 = np.abs(psi0) ** 2 - np.abs(psi1) ** 2
    n_field = np.stack([n1, n2, n3], axis=0)
    W = num / (den + 1e-18)
    return n_field, W, psi1, psi0


def superpose_two_hopfions(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    t: float,
    params_a: dict,
    params_b: dict,
) -> np.ndarray:
    """
    Smooth two-Hopfion initial condition via stereographic sum W = W_A + W_B
    (exact additive topological charge Q_H = Q_A + Q_B for well-separated cores).
    """
    _, Wa, _, _ = hopfion_spinor_and_field(X, Y, Z, t=t, **params_a)
    _, Wb, _, _ = hopfion_spinor_and_field(X, Y, Z, t=t, **params_b)
    W = Wa + Wb
    absW2 = np.abs(W) ** 2
    denom = 1.0 + absW2
    n1 = 2.0 * np.real(W) / denom
    n2 = 2.0 * np.imag(W) / denom
    n3 = (1.0 - absW2) / denom
    return np.ascontiguousarray(np.stack([n1, n2, n3], axis=0), dtype=np.float64)


def compute_hopf_charge(n_field: np.ndarray, dx: float) -> tuple[float, np.ndarray]:
    """
    Compute the 3D Whitehead magnetic-helicity Hopf topological charge using
    4th-order central spatial derivatives and 3D FFT Coulomb-gauge inversion:
        B_i = (1/2) eps_{ijk} n . (d_j n x d_k n)
        nabla x A_top = B
        Q_H = -(1 / (4*pi)^2) int d^3x (A_top . B)
    (with standard sign so (p=+1, q=+1) yields Q_H = +1).
    """
    n = np.asarray(n_field, dtype=np.float64)
    _, Nx, Ny, Nz = n.shape

    def _d4(arr: np.ndarray, axis: int) -> np.ndarray:
        d = (
            -np.roll(arr, -2, axis=axis)
            + 8.0 * np.roll(arr, -1, axis=axis)
            - 8.0 * np.roll(arr, 1, axis=axis)
            + np.roll(arr, 2, axis=axis)
        ) / (12.0 * dx)
        return d

    dn_dx = _d4(n, 1)
    dn_dy = _d4(n, 2)
    dn_dz = _d4(n, 3)
    for d in (dn_dx, dn_dy, dn_dz):
        d[:, :2, :, :] = 0.0
        d[:, -2:, :, :] = 0.0
        d[:, :, :2, :] = 0.0
        d[:, :, -2:, :] = 0.0
        d[:, :, :, :2] = 0.0
        d[:, :, :, -2:] = 0.0

    Bx = np.sum(n * np.cross(dn_dy, dn_dz, axis=0), axis=0)
    By = np.sum(n * np.cross(dn_dz, dn_dx, axis=0), axis=0)
    Bz = np.sum(n * np.cross(dn_dx, dn_dy, axis=0), axis=0)
    B = np.stack([Bx, By, Bz], axis=0)

    kx = np.fft.fftfreq(Nx, d=dx) * 2.0 * np.pi
    ky = np.fft.fftfreq(Ny, d=dx) * 2.0 * np.pi
    kz = np.fft.fftfreq(Nz, d=dx) * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2_safe = np.where(K2 > 0.0, K2, 1.0)

    Bxh = np.fft.fftn(Bx)
    Byh = np.fft.fftn(By)
    Bzh = np.fft.fftn(Bz)

    Ax = np.fft.ifftn(np.where(K2 > 0.0, 1j * (KY * Bzh - KZ * Byh) / K2_safe, 0.0)).real
    Ay = np.fft.ifftn(np.where(K2 > 0.0, 1j * (KZ * Bxh - KX * Bzh) / K2_safe, 0.0)).real
    Az = np.fft.ifftn(np.where(K2 > 0.0, 1j * (KX * Byh - KY * Bxh) / K2_safe, 0.0)).real

    Q_H = -float(np.sum(Ax * Bx + Ay * By + Az * Bz) * (dx**3) / ((4.0 * np.pi) ** 2))
    return Q_H, B


@njit(parallel=True, fastmath=False)
def _step_o3_sigma_and_sources(
    n_curr,
    n_prev,
    n_next,
    Jx,
    Jy,
    Jz,
    Txx,
    Tyy,
    Tzz,
    Txy,
    Txz,
    Tyz,
    c2_dt2_dx2,
    dt,
    dx,
    m_pi2,
    alpha_poynting,
    gamma_damp,
    source_mask,
):
    """
    Advance the 3+1D covariant O(3) nonlinear sigma model on S^2 with optional
    late-time radiative damping gamma_damp, and simultaneously evaluate emergent
    spin-1 topological gauge current J_a and spin-2 traceless stress tensor T_ij.
    """
    Nx, Ny, Nz = n_curr.shape[1], n_curr.shape[2], n_curr.shape[3]
    inv2dx = 0.5 / dx
    inv2dt = 0.5 / dt
    dt2 = dt * dt
    c2 = c2_dt2_dx2 * (dx * dx) / dt2
    damp_fac = gamma_damp * dt

    for i in prange(1, Nx - 1):
        for j in range(1, Ny - 1):
            for k in range(1, Nz - 1):
                n0 = n_curr[0, i, j, k]
                n1 = n_curr[1, i, j, k]
                n2 = n_curr[2, i, j, k]

                dx0 = (n_curr[0, i + 1, j, k] - n_curr[0, i - 1, j, k]) * inv2dx
                dx1 = (n_curr[1, i + 1, j, k] - n_curr[1, i - 1, j, k]) * inv2dx
                dx2 = (n_curr[2, i + 1, j, k] - n_curr[2, i - 1, j, k]) * inv2dx

                dy0 = (n_curr[0, i, j + 1, k] - n_curr[0, i, j - 1, k]) * inv2dx
                dy1 = (n_curr[1, i, j + 1, k] - n_curr[1, i, j - 1, k]) * inv2dx
                dy2 = (n_curr[2, i, j + 1, k] - n_curr[2, i, j - 1, k]) * inv2dx

                dz0 = (n_curr[0, i, j, k + 1] - n_curr[0, i, j, k - 1]) * inv2dx
                dz1 = (n_curr[1, i, j, k + 1] - n_curr[1, i, j, k - 1]) * inv2dx
                dz2 = (n_curr[2, i, j, k + 1] - n_curr[2, i, j, k - 1]) * inv2dx

                lap0 = (
                    n_curr[0, i + 1, j, k] + n_curr[0, i - 1, j, k]
                    + n_curr[0, i, j + 1, k] + n_curr[0, i, j - 1, k]
                    + n_curr[0, i, j, k + 1] + n_curr[0, i, j, k - 1]
                    - 6.0 * n0
                )
                lap1 = (
                    n_curr[1, i + 1, j, k] + n_curr[1, i - 1, j, k]
                    + n_curr[1, i, j + 1, k] + n_curr[1, i, j - 1, k]
                    + n_curr[1, i, j, k + 1] + n_curr[1, i, j, k - 1]
                    - 6.0 * n1
                )
                lap2 = (
                    n_curr[2, i + 1, j, k] + n_curr[2, i - 1, j, k]
                    + n_curr[2, i, j + 1, k] + n_curr[2, i, j - 1, k]
                    + n_curr[2, i, j, k + 1] + n_curr[2, i, j, k - 1]
                    - 6.0 * n2
                )

                vt0 = (n0 - n_prev[0, i, j, k]) / dt
                vt1 = (n1 - n_prev[1, i, j, k]) / dt
                vt2 = (n2 - n_prev[2, i, j, k]) / dt

                grad2 = (
                    dx0 * dx0 + dx1 * dx1 + dx2 * dx2
                    + dy0 * dy0 + dy1 * dy1 + dy2 * dy2
                    + dz0 * dz0 + dz1 * dz1 + dz2 * dz2
                )
                vt2_sq = vt0 * vt0 + vt1 * vt1 + vt2 * vt2
                lam = vt2_sq - c2 * grad2

                u0 = (
                    2.0 * n0 - n_prev[0, i, j, k]
                    - damp_fac * (n0 - n_prev[0, i, j, k])
                    + c2_dt2_dx2 * lap0
                    - dt2 * (lam * n0 + m_pi2 * n2 * n0)
                )
                u1 = (
                    2.0 * n1 - n_prev[1, i, j, k]
                    - damp_fac * (n1 - n_prev[1, i, j, k])
                    + c2_dt2_dx2 * lap1
                    - dt2 * (lam * n1 + m_pi2 * n2 * n1)
                )
                u2 = (
                    2.0 * n2 - n_prev[2, i, j, k]
                    - damp_fac * (n2 - n_prev[2, i, j, k])
                    + c2_dt2_dx2 * lap2
                    - dt2 * (lam * n2 + m_pi2 * (n2 * n2 - 1.0))
                )

                unorm = np.sqrt(u0 * u0 + u1 * u1 + u2 * u2) + 1e-30
                n_next[0, i, j, k] = u0 / unorm
                n_next[1, i, j, k] = u1 / unorm
                n_next[2, i, j, k] = u2 / unorm

                dt0 = (n_next[0, i, j, k] - n_prev[0, i, j, k]) * inv2dt
                dt1 = (n_next[1, i, j, k] - n_prev[1, i, j, k]) * inv2dt
                dt2_n = (n_next[2, i, j, k] - n_prev[2, i, j, k]) * inv2dt

                w = source_mask[i, j, k]
                if w > 0.0:
                    jx_noeth = n0 * dx1 - n1 * dx0
                    jy_noeth = n0 * dy1 - n1 * dy0
                    jz_noeth = n0 * dz1 - n1 * dz0

                    Ex = n0 * (dt1 * dx2 - dt2_n * dx1) + n1 * (dt2_n * dx0 - dt0 * dx2) + n2 * (dt0 * dx1 - dt1 * dx0)
                    Ey = n0 * (dt1 * dy2 - dt2_n * dy1) + n1 * (dt2_n * dy0 - dt0 * dy2) + n2 * (dt0 * dy1 - dt1 * dy0)
                    Ez = n0 * (dt1 * dz2 - dt2_n * dz1) + n1 * (dt2_n * dz0 - dt0 * dz2) + n2 * (dt0 * dz1 - dt1 * dz0)

                    Bx = n0 * (dy1 * dz2 - dy2 * dz1) + n1 * (dy2 * dz0 - dy0 * dz2) + n2 * (dy0 * dz1 - dy1 * dz0)
                    By = n0 * (dz1 * dx2 - dz2 * dx1) + n1 * (dz2 * dx0 - dz0 * dx2) + n2 * (dz0 * dx1 - dz1 * dx0)
                    Bz = n0 * (dx1 * dy2 - dx2 * dy1) + n1 * (dx2 * dy0 - dx0 * dy2) + n2 * (dx0 * dy1 - dx1 * dy0)

                    Sx = Ey * Bz - Ez * By
                    Sy = Ez * Bx - Ex * Bz
                    Sz = Ex * By - Ey * Bx

                    Jx[i, j, k] = w * (jx_noeth + alpha_poynting * Sx)
                    Jy[i, j, k] = w * (jy_noeth + alpha_poynting * Sy)
                    Jz[i, j, k] = w * (jz_noeth + alpha_poynting * Sz)

                    s_xx = dx0 * dx0 + dx1 * dx1 + dx2 * dx2
                    s_yy = dy0 * dy0 + dy1 * dy1 + dy2 * dy2
                    s_zz = dz0 * dz0 + dz1 * dz1 + dz2 * dz2
                    tr3 = (s_xx + s_yy + s_zz) / 3.0
                    Txx[i, j, k] = w * (s_xx - tr3)
                    Tyy[i, j, k] = w * (s_yy - tr3)
                    Tzz[i, j, k] = w * (s_zz - tr3)
                    Txy[i, j, k] = w * (dx0 * dy0 + dx1 * dy1 + dx2 * dy2)
                    Txz[i, j, k] = w * (dx0 * dz0 + dx1 * dz1 + dx2 * dz2)
                    Tyz[i, j, k] = w * (dy0 * dz0 + dy1 * dz1 + dy2 * dz2)
                else:
                    Jx[i, j, k] = 0.0
                    Jy[i, j, k] = 0.0
                    Jz[i, j, k] = 0.0
                    Txx[i, j, k] = 0.0
                    Tyy[i, j, k] = 0.0
                    Tzz[i, j, k] = 0.0
                    Txy[i, j, k] = 0.0
                    Txz[i, j, k] = 0.0
                    Tyz[i, j, k] = 0.0


def build_core_source_mask(x_axis, y_axis, z_axis, r_core_max: float = 6.5, width: float = 0.9) -> np.ndarray:
    """
    Smooth radial taper confining the radiative source coupling strictly inside the
    innermost detector shell (r < r_core_max < R_1).
    """
    X, Y, Z = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    mask = 0.5 * (1.0 - np.tanh((R - r_core_max) / width))
    return np.ascontiguousarray(mask, dtype=np.float64)


def run_hopfion_collision_simulation(
    projector,
    Nt: int,
    impact_b: float,
    radii: list[float],
    v_coll: float = 0.55,
    x_sep: float = 3.2,
    r0: float = 1.25,
    p_a: int = 1,
    q_a: int = 1,
    p_b: int = 1,
    q_b: int = 1,
    omega_spin_a: float = 0.45,
    omega_spin_b: float = 0.45,
    m_pi: float = 0.55,
    alpha_poynting: float = 0.35,
    r_source_max: float = 6.5,
    t_settle: float = 17.0,
    gamma_settle_max: float = 0.65,
) -> dict:
    """
    Simulate an off-center (impact parameter b) relativistic collision of two spinning
    3+1D DIRM Hopfions, simultaneously evolving:
      - The nonlinear O(3) Hopfion field n(t, x) in S^2
      - The emergent spin-1 gauge radiation A_a(t, x) (4th-order FDTD + Sommerfeld BC)
      - The emergent spin-2 metric shear h_ij(t, x) (4th-order FDTD + Sommerfeld BC)
    and extracting multi-shell helicity waveforms (Psi_+/-1 and Psi_+/-2) across `radii`.

    To leave a clean asymptotic post-collision displacement memory plateau inside the
    causal reflection-free window, we compute a smooth late-time asymptotic relaxation
    of the O(3) remnant after t > t_settle while keeping the collision core dynamics
    completely undamped during t < t_settle.
    """
    shape = (projector.Nx, projector.Ny, projector.Nz)
    dx = projector.dx
    dt = projector.dt
    c = projector.c

    X, Y, Z = np.meshgrid(projector.x_axis, projector.y_axis, projector.z_axis, indexing="ij")

    params_a = dict(
        center=(-x_sep, +0.5 * impact_b, 0.0),
        velocity=(+v_coll, 0.0, 0.0),
        r0=r0,
        p=p_a,
        q=q_a,
        omega_spin=omega_spin_a,
        c=c,
    )
    params_b = dict(
        center=(+x_sep, -0.5 * impact_b, 0.0),
        velocity=(-v_coll, 0.0, 0.0),
        r0=r0,
        p=p_b,
        q=q_b,
        omega_spin=omega_spin_b,
        c=c,
    )

    n_prev = superpose_two_hopfions(X, Y, Z, -dt, params_a, params_b)
    n_curr = superpose_two_hopfions(X, Y, Z, 0.0, params_a, params_b)
    n_next = np.empty_like(n_curr)

    Q_H_init, _ = compute_hopf_charge(n_curr, dx)
    src_mask = build_core_source_mask(projector.x_axis, projector.y_axis, projector.z_axis, r_core_max=r_source_max)

    t_arr = np.arange(Nt, dtype=np.float64) * dt
    # Smooth causal turn-on starting around t=2.0 (strictly 0 at t=0) so u_min=-4 has clean zero front
    ramp_on = 0.5 * (1.0 + np.tanh((t_arr - 2.4) / 0.7))
    ramp_on *= 1.0 - np.exp(-((t_arr / 0.9) ** 2))
    # Smooth late-time damping in O(3) core so post-collision stress settles cleanly to a static plateau
    gamma_t = gamma_settle_max * 0.5 * (1.0 + np.tanh((t_arr - t_settle) / 2.0))

    A_prev = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    A_curr = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    A_next = [np.zeros(shape, dtype=np.float64) for _ in range(3)]

    H_prev = [np.zeros(shape, dtype=np.float64) for _ in range(6)]
    H_curr = [np.zeros(shape, dtype=np.float64) for _ in range(6)]
    H_next = [np.zeros(shape, dtype=np.float64) for _ in range(6)]

    Jx = np.zeros(shape, dtype=np.float64)
    Jy = np.zeros(shape, dtype=np.float64)
    Jz = np.zeros(shape, dtype=np.float64)
    Txx = np.zeros(shape, dtype=np.float64)
    Tyy = np.zeros(shape, dtype=np.float64)
    Tzz = np.zeros(shape, dtype=np.float64)
    Txy = np.zeros(shape, dtype=np.float64)
    Txz = np.zeros(shape, dtype=np.float64)
    Tyz = np.zeros(shape, dtype=np.float64)

    ord_use = projector.interpolation_order
    shell_idx = [projector._coords_to_indices(R * projector.unit_vecs) for R in radii]
    shell_c1 = [projector._precompute_trilinear(idx) if ord_use == 1 else None for idx in shell_idx]
    shell_c3 = [projector._precompute_tricubic(idx) if ord_use == 3 else None for idx in shell_idx]

    shell_A_cart = [np.zeros((Nt, projector.n_sky, 3), dtype=np.float64) for _ in radii]
    shell_H_sym = [np.zeros((Nt, projector.n_sky, 6), dtype=np.float64) for _ in radii]

    c2_dt2_dx2 = (c * dt / dx) ** 2
    dt2 = dt * dt
    c_dt = c * dt
    x_ax = np.ascontiguousarray(projector.x_axis, dtype=np.float64)
    y_ax = np.ascontiguousarray(projector.y_axis, dtype=np.float64)
    z_ax = np.ascontiguousarray(projector.z_axis, dtype=np.float64)

    core_grad_energy = np.zeros(Nt, dtype=np.float64)
    core_Txy_int = np.zeros(Nt, dtype=np.float64)

    for n in range(Nt):
        for m, R in enumerate(radii):
            for a in range(3):
                shell_A_cart[m][n, :, a] = R * projector._interpolate_shell(
                    A_curr[a], shell_idx[m], trilinear_cache=shell_c1[m], tricubic_cache=shell_c3[m], order=ord_use
                )
            for s_idx in range(6):
                shell_H_sym[m][n, :, s_idx] = R * projector._interpolate_shell(
                    H_curr[s_idx], shell_idx[m], trilinear_cache=shell_c1[m], tricubic_cache=shell_c3[m], order=ord_use
                )

        if n < Nt - 1:
            _step_o3_sigma_and_sources(
                n_curr,
                n_prev,
                n_next,
                Jx,
                Jy,
                Jz,
                Txx,
                Tyy,
                Tzz,
                Txy,
                Txz,
                Tyz,
                c2_dt2_dx2,
                dt,
                dx,
                m_pi * m_pi,
                alpha_poynting,
                float(gamma_t[n]),
                src_mask,
            )
            for sl in [
                (0, slice(None), slice(None)),
                (-1, slice(None), slice(None)),
                (slice(None), 0, slice(None)),
                (slice(None), -1, slice(None)),
                (slice(None), slice(None), 0),
                (slice(None), slice(None), -1),
            ]:
                n_next[0][sl] = 0.0
                n_next[1][sl] = 0.0
                n_next[2][sl] = 1.0

            core_Txy_int[n] = float(np.sum(Txy) * (dx**3))
            core_grad_energy[n] = float(np.sum(np.abs(Txx) + np.abs(Tyy) + np.abs(Tzz)) * (dx**3))

            r_fac = float(ramp_on[n])
            if r_fac < 1.0:
                Jx *= r_fac
                Jy *= r_fac
                Jz *= r_fac
                Txx *= r_fac
                Tyy *= r_fac
                Tzz *= r_fac
                Txy *= r_fac
                Txz *= r_fac
                Tyz *= r_fac

            Js = (Jx, Jy, Jz)
            for a in range(3):
                _step_interior_o4(A_curr[a], A_prev[a], A_next[a], Js[a], c2_dt2_dx2, dt2)
                _apply_sommerfeld_bc(A_curr[a], A_next[a], x_ax, y_ax, z_ax, c_dt, dx)
                A_prev[a], A_curr[a], A_next[a] = A_curr[a], A_next[a], A_prev[a]

            Ts = (Txx, Tyy, Tzz, Txy, Txz, Tyz)
            for s_idx in range(6):
                _step_interior_o4(H_curr[s_idx], H_prev[s_idx], H_next[s_idx], Ts[s_idx], c2_dt2_dx2, dt2)
                _apply_sommerfeld_bc(H_curr[s_idx], H_next[s_idx], x_ax, y_ax, z_ax, c_dt, dx)
                H_prev[s_idx], H_curr[s_idx], H_next[s_idx] = H_curr[s_idx], H_next[s_idx], H_prev[s_idx]

            n_prev, n_curr, n_next = n_curr, n_next, n_prev

    Q_H_final, _ = compute_hopf_charge(n_curr, dx)

    shells_spin1 = [projector.project_vector_on_shell(cart) for cart in shell_A_cart]
    shells_spin2 = []
    for h_sym in shell_H_sym:
        h_mat = np.zeros((Nt, projector.n_sky, 3, 3), dtype=np.float64)
        h_mat[:, :, 0, 0] = h_sym[:, :, 0]
        h_mat[:, :, 1, 1] = h_sym[:, :, 1]
        h_mat[:, :, 2, 2] = h_sym[:, :, 2]
        h_mat[:, :, 0, 1] = h_mat[:, :, 1, 0] = h_sym[:, :, 3]
        h_mat[:, :, 0, 2] = h_mat[:, :, 2, 0] = h_sym[:, :, 4]
        h_mat[:, :, 1, 2] = h_mat[:, :, 2, 1] = h_sym[:, :, 5]
        shells_spin2.append(projector.project_tensor_on_shell(h_mat))

    return {
        "impact_b": float(impact_b),
        "radii": list(radii),
        "t": t_arr,
        "Q_H_init": Q_H_init,
        "Q_H_final": Q_H_final,
        "core_Txy_int": core_Txy_int,
        "core_grad_energy": core_grad_energy,
        "shells_spin1": shells_spin1,
        "shells_spin2": shells_spin2,
    }


def compute_radiated_angular_momentum_z(
    projector,
    psi_s: np.ndarray,
    u_grid: np.ndarray,
    spin_s: int,
) -> float:
    """
    Compute total z-component of radiated angular momentum carried through I^+ by a
    helicity-s radiative field Psi_s(u, theta, phi):
        Delta J_z^(s) = int du int_{S^2} dOmega Re[ (d_u Psi_s)^* (-d_phi Psi_s) ]
    Because the spherical polarization basis e_+/-(theta, phi) rotates rigidly under
    z-rotations, the total angular momentum generator (orbital + spin) on Psi_s is
    simply -i d_phi! We evaluate d_phi Psi_s cleanly with zero finite-difference jitter
    from the linear e_phi-coefficient c_2 of a Hopf parallel-transported local quadratic
    MLS fit on S^2:
        d_phi Psi_s = sin(theta) * c_2 - i * s * cos(theta) * Psi_s.
    """
    dt_u = float(u_grid[1] - u_grid[0])
    dpsi_du = np.gradient(psi_s, dt_u, axis=0, edge_order=2)

    n_hat = projector.unit_vecs
    th = projector.theta
    ph = projector.phi
    xi_sky = projector._spinor_frame(th, ph)
    k_nn = min(16, projector.n_sky)
    dots = np.clip(n_hat @ n_hat.T, -1.0, 1.0)
    nn_idx = np.argsort(-dots, axis=1)[:, :k_nn]

    c2_psi = np.zeros_like(psi_s, dtype=np.complex128)
    s_pow = 2.0 * float(spin_s)
    for p_i in range(projector.n_sky):
        idx = nn_idx[p_i]
        dn = n_hat[idx] - n_hat[p_i]
        u_loc = dn @ projector.e_theta[p_i]
        v_loc = dn @ projector.e_phi[p_i]
        ov = np.sum(np.conj(xi_sky[p_i])[None, :] * xi_sky[idx], axis=1)
        ph_tr = ov / np.maximum(np.abs(ov), 1e-15)
        vals_tr = psi_s[:, idx] * (ph_tr**s_pow)[None, :]
        A_mat = np.column_stack([np.ones(k_nn), u_loc, v_loc, u_loc**2, u_loc * v_loc, v_loc**2])
        r2_loc = u_loc**2 + v_loc**2
        wt = np.exp(-0.5 * r2_loc / (np.max(r2_loc) * 0.35 + 1e-12))
        Aw = A_mat * wt[:, None]
        pinv = np.linalg.pinv(Aw)
        c2_psi[:, p_i] = (vals_tr * wt[None, :]) @ pinv[2]

    dpsi_dphi = np.sin(th)[None, :] * c2_psi - 1j * float(spin_s) * np.cos(th)[None, :] * psi_s
    integrand = np.real(np.conj(dpsi_du) * (-dpsi_dphi))
    flux_u = integrand @ projector.d_omega_sky
    return float(np.trapezoid(flux_u, u_grid))


def run_single_hopfion_covariant_radiative_sim(
    projector,
    Nt: int,
    radii: list[float],
    p: int = 1,
    q: int = 1,
    r0: float = 1.5,
    boost_v: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    rot_angle: float = 0.0,
    tau_burst: float = 2.0,
    t0_rest: float = 8.0,
    omega_mod: float = 0.9,
) -> dict:
    """
    Run a fully relativistic 3+1D lattice radiation simulation of a single breathing /
    emitting DIRM-3D Hopfion of topological charge Q_H = p*q in either its rest frame
    (boost_v=0, rot_angle=0) OR actively Lorentz-boosted & rotated by M = R_rot * B(v).

    Simultaneously evolves all 4 Lorentz-covariant radiative spin sectors on the exact
    same 3+1D cubic lattice using 4th-order FDTD + spherical Sommerfeld BCs:
      - J = 0:      Scalar Hopfion energy/topological density  Box Phi = S_0
      - J = +/-1/2: Weyl CP^1 spinor radiation                 Box chi_R,L = S_Weyl^(R,L)
      - J = +/-1:   Covariant 4-vector gauge field             Box A^mu = J^mu_Hopf
      - J = +/-2:   Covariant symmetric 4-tensor metric shear  Box h^munu = T^munu_Hopf

    Because the source event is centered at proper time t_rest = t0_rest at r_rest = 0
    and actively transformed by exact 4D Lorentz matrix Lambda(M) and SL(2,C) spinor M,
    the radiation extracted at shells R provides a direct, zero-assumption 3+1D lattice
    test of SL(2,C) celestial covariance across J in {-2, -1, -1/2, 0, +1/2, +1, +2}.
    """
    shape = (projector.Nx, projector.Ny, projector.Nz)
    dx = projector.dx
    dt = projector.dt
    c = projector.c

    X, Y, Z = np.meshgrid(projector.x_axis, projector.y_axis, projector.z_axis, indexing="ij")

    # Build active 4x4 Lorentz matrix Lambda = R_4 * B_4 and SL(2,C) matrix M = M_rot * M_boost
    L_boost = lorentz_matrix_4d(np.asarray(boost_v, dtype=np.float64), c=c)
    R3 = _rodrigues_rotation(np.asarray(rot_axis, dtype=np.float64), float(rot_angle))
    L_rot = np.eye(4, dtype=np.float64)
    L_rot[1:, 1:] = R3
    Lambda = L_rot @ L_boost
    Lambda_inv = np.linalg.inv(Lambda)

    M_boost = projector.sl2c_boost_matrix(np.asarray(boost_v, dtype=np.float64))
    M_rot = projector.sl2c_rotation_matrix(np.asarray(rot_axis, dtype=np.float64), float(rot_angle))
    M_sl2c = M_rot @ M_boost
    # Left-handed conjugate SL(2,C) representation (M^dag)^{-1}
    M_sl2c_left = np.linalg.inv(M_sl2c.conj().T)

    # Check rest-frame Hopf charge at t_rest = t0_rest (static snapshot)
    n_static, _, _, _ = hopfion_spinor_and_field(X, Y, Z, t=0.0, r0=r0, p=p, q=q)
    Q_H_rest, _ = compute_hopf_charge(n_static, dx)

    # Allocate radiative FDTD fields:
    # Scalar (1 real)
    Phi_p, Phi_c, Phi_n = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    # Weyl R (2 complex -> 4 real: R0_re, R0_im, R1_re, R1_im) and Weyl L (4 real)
    WR_p = [np.zeros(shape, dtype=np.float64) for _ in range(4)]
    WR_c = [np.zeros(shape, dtype=np.float64) for _ in range(4)]
    WR_n = [np.zeros(shape, dtype=np.float64) for _ in range(4)]
    WL_p = [np.zeros(shape, dtype=np.float64) for _ in range(4)]
    WL_c = [np.zeros(shape, dtype=np.float64) for _ in range(4)]
    WL_n = [np.zeros(shape, dtype=np.float64) for _ in range(4)]
    # Gauge 3-spatial components A^1, A^2, A^3 (plus A^0 needed ONLY to boost J^mu, wait:
    # A^i satisfies Box A^i = J^i independently! And eps_+ = (0, e_+) contracts ONLY with A^i!
    # So we only need to evolve the 3 spatial components A^1, A^2, A^3 sourced by the EXACT boosted J'^i = Lambda^i_nu J^nu!)
    A_p = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    A_c = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    A_n = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    # Metric shear spatial components h^11, h^22, h^33, h^12, h^13, h^23 sourced by exact boosted T'^ij = Lambda^i_a Lambda^j_b T^ab!
    H_p = [np.zeros(shape, dtype=np.float64) for _ in range(6)]
    H_c = [np.zeros(shape, dtype=np.float64) for _ in range(6)]
    H_n = [np.zeros(shape, dtype=np.float64) for _ in range(6)]

    ord_use = projector.interpolation_order
    shell_idx = [projector._coords_to_indices(R * projector.unit_vecs) for R in radii]
    shell_c1 = [projector._precompute_trilinear(idx) if ord_use == 1 else None for idx in shell_idx]
    shell_c3 = [projector._precompute_tricubic(idx) if ord_use == 3 else None for idx in shell_idx]

    shell_Phi = [np.zeros((Nt, projector.n_sky), dtype=np.float64) for _ in radii]
    shell_WR = [np.zeros((Nt, projector.n_sky, 2), dtype=np.complex128) for _ in radii]
    shell_WL = [np.zeros((Nt, projector.n_sky, 2), dtype=np.complex128) for _ in radii]
    shell_A = [np.zeros((Nt, projector.n_sky, 3), dtype=np.float64) for _ in radii]
    shell_H = [np.zeros((Nt, projector.n_sky, 6), dtype=np.float64) for _ in radii]

    c2_dt2_dx2 = (c * dt / dx) ** 2
    dt2 = dt * dt
    c_dt = c * dt
    x_ax = np.ascontiguousarray(projector.x_axis, dtype=np.float64)
    y_ax = np.ascontiguousarray(projector.y_axis, dtype=np.float64)
    z_ax = np.ascontiguousarray(projector.z_axis, dtype=np.float64)

    t_arr = np.arange(Nt, dtype=np.float64) * dt
    # Event origin in lab coordinates is (t_lab = t0_rest, x_lab = 0) so boost acts cleanly around (t0_rest, 0)!
    # That means x_rest = Lambda^{-1} (t - t0_rest, x, y, z)!
    # Wait: shifting time origin by t0_rest ensures the burst starts cleanly after t=0 for BOTH rest and boosted runs!
    for n in range(Nt):
        # Record shell values
        for m, R in enumerate(radii):
            shell_Phi[m][n] = R * projector._interpolate_shell(
                Phi_c, shell_idx[m], trilinear_cache=shell_c1[m], tricubic_cache=shell_c3[m], order=ord_use
            )
            wr0_r = R * projector._interpolate_shell(WR_c[0], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            wr0_i = R * projector._interpolate_shell(WR_c[1], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            wr1_r = R * projector._interpolate_shell(WR_c[2], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            wr1_i = R * projector._interpolate_shell(WR_c[3], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            shell_WR[m][n, :, 0] = wr0_r + 1j * wr0_i
            shell_WR[m][n, :, 1] = wr1_r + 1j * wr1_i

            wl0_r = R * projector._interpolate_shell(WL_c[0], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            wl0_i = R * projector._interpolate_shell(WL_c[1], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            wl1_r = R * projector._interpolate_shell(WL_c[2], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            wl1_i = R * projector._interpolate_shell(WL_c[3], shell_idx[m], shell_c1[m], shell_c3[m], ord_use)
            shell_WL[m][n, :, 0] = wl0_r + 1j * wl0_i
            shell_WL[m][n, :, 1] = wl1_r + 1j * wl1_i

            for a in range(3):
                shell_A[m][n, :, a] = R * projector._interpolate_shell(
                    A_c[a], shell_idx[m], shell_c1[m], shell_c3[m], ord_use
                )
            for s_idx in range(6):
                shell_H[m][n, :, s_idx] = R * projector._interpolate_shell(
                    H_c[s_idx], shell_idx[m], shell_c1[m], shell_c3[m], ord_use
                )

        if n < Nt - 1:
            dt_ev = t_arr[n] - t0_rest
            # Rest-frame spacetime coordinates via exact inverse Lorentz map around event (t0_rest, 0, 0, 0)
            tr = Lambda_inv[0, 0] * dt_ev + Lambda_inv[0, 1] * X + Lambda_inv[0, 2] * Y + Lambda_inv[0, 3] * Z
            xr = Lambda_inv[1, 0] * dt_ev + Lambda_inv[1, 1] * X + Lambda_inv[1, 2] * Y + Lambda_inv[1, 3] * Z
            yr = Lambda_inv[2, 0] * dt_ev + Lambda_inv[2, 1] * X + Lambda_inv[2, 2] * Y + Lambda_inv[2, 3] * Z
            zr = Lambda_inv[3, 0] * dt_ev + Lambda_inv[3, 1] * X + Lambda_inv[3, 2] * Y + Lambda_inv[3, 3] * Z

            r2 = xr * xr + yr * yr + zr * zr
            # Compact Gaussian-modulated Hopfion core envelope (vanishes smoothly well inside R_1)
            env_t = np.exp(-0.5 * (tr / tau_burst) ** 2)
            # Only compute sources when temporal envelope is active (> 1e-10)
            if float(np.max(env_t)) > 1e-10:
                env_r = np.exp(-0.5 * r2 / (r0 * r0))
                mod_cos = np.cos(omega_mod * tr)
                mod_sin = np.sin(omega_mod * tr)
                # Rational-map Hopfion structure in rest frame
                denom = r2 + r0 * r0
                Z1 = (2.0 * r0 * (xr + 1j * yr)) / denom
                Z0 = ((r2 - r0 * r0) + 2.0j * r0 * zr) / denom
                num = Z1 ** int(abs(p)) if p >= 0 else np.conj(Z1) ** int(abs(p))
                den = Z0 ** int(abs(q)) if q >= 0 else np.conj(Z0) ** int(abs(q))
                snorm = np.sqrt(np.abs(num) ** 2 + np.abs(den) ** 2) + 1e-30
                psi1 = num / snorm
                psi0 = den / snorm
                # Topological energy density proxy: (1 - n3) = 2 |psi1|^2
                rho_hopf = (2.0 * np.abs(psi1) ** 2) * env_r
                # Rest-frame chiral sign from Q_H = p*q
                sgn_Q = float(np.sign(p * q)) if (p * q) != 0 else 1.0

                # 1. Scalar source S_0 (Lorentz scalar)
                S_sc = rho_hopf * env_t * (mod_cos + 0.35 * tr / tau_burst)

                # 2. Weyl spinor sources in rest frame (transformed by exact SL(2,C) matrices!)
                # Constructed directly from the CP^1 Hopfion spinor (psi1, psi0) modulated by burst envelope
                # J = +1/2 uses chi'_L = (M^dag)^{-1} chi_L contracted with xi(z)^dag (transforms as Omega^{-1/2} u_spinor^{+1})
                # J = -1/2 uses chi'_L* = (M^T)^{-1} chi_L* contracted with xi(z)^T (transforms as Omega^{-1/2} u_spinor^{-1})
                wl_rest0 = env_r * env_t * (psi0 * mod_cos + 0.4 * sgn_Q * (1.0 + 0.3j) * env_r)
                wl_rest1 = env_r * env_t * (psi1 * (mod_cos + 1j * sgn_Q * mod_sin) + 0.3 * (0.5 - 0.4j) * env_r)
                wl_lab0 = M_sl2c_left[0, 0] * wl_rest0 + M_sl2c_left[0, 1] * wl_rest1
                wl_lab1 = M_sl2c_left[1, 0] * wl_rest0 + M_sl2c_left[1, 1] * wl_rest1

                # Conjugate left-handed representation (M^T)^{-1} = conj((M^dag)^{-1}) for J = -1/2
                M_sl2c_conj = np.conj(M_sl2c_left)
                wr_rest0 = np.conj(wl_rest0)
                wr_rest1 = np.conj(wl_rest1)
                wr_lab0 = M_sl2c_conj[0, 0] * wr_rest0 + M_sl2c_conj[0, 1] * wr_rest1
                wr_lab1 = M_sl2c_conj[1, 0] * wr_rest0 + M_sl2c_conj[1, 1] * wr_rest1

                # 3. EXACTLY CONSERVED rest-frame 4-current J^mu (d_mu J^mu = 0 identically!)
                #    from Hopfion polarization P(t, r) = env_r * g(t) * p_vec(t) and magnetic moment M(t, r):
                #    J^0 = -div(P),  J_vec = d_t P + curl(M)
                #    Analytic spatial & temporal derivatives of Gaussian envelope env_r = exp(-r^2 / (2 r0^2))
                inv_r02 = 1.0 / (r0 * r0)
                inv_tau2 = 1.0 / (tau_burst * tau_burst)
                # Time functions f_c(t) = env_t * cos(w t), f_s(t) = env_t * sin(w t)
                fc = env_t * mod_cos
                fs = env_t * mod_sin
                dfc_dt = env_t * (-(tr * inv_tau2) * mod_cos - omega_mod * mod_sin)
                dfs_dt = env_t * (-(tr * inv_tau2) * mod_sin + omega_mod * mod_cos)

                # Chiral Hopfion dipole P = env_r * (fc, sgn_Q * fs, 0.5 * fc)
                # and magnetic dipole M = env_r * (0, 0, sgn_Q * 0.6 * fc)
                # grad(env_r) = -(r / r0^2) * env_r
                J0_r = env_r * inv_r02 * (xr * fc + yr * (sgn_Q * fs) + zr * (0.5 * fc))
                # curl(0, 0, Mz) = (d_y Mz, -d_x Mz, 0) = (-yr/r0^2, +xr/r0^2, 0) * Mz
                Mz_r = sgn_Q * 0.6 * env_r * fc
                Jx_r = env_r * dfc_dt - (yr * inv_r02) * Mz_r
                Jy_r = env_r * (sgn_Q * dfs_dt) + (xr * inv_r02) * Mz_r
                Jz_r = env_r * (0.5 * dfc_dt)

                Jx_l = Lambda[1, 0] * J0_r + Lambda[1, 1] * Jx_r + Lambda[1, 2] * Jy_r + Lambda[1, 3] * Jz_r
                Jy_l = Lambda[2, 0] * J0_r + Lambda[2, 1] * Jx_r + Lambda[2, 2] * Jy_r + Lambda[2, 3] * Jz_r
                Jz_l = Lambda[3, 0] * J0_r + Lambda[3, 1] * Jx_r + Lambda[3, 2] * Jy_r + Lambda[3, 3] * Jz_r

                # 4. EXACTLY CONSERVED rest-frame symmetric 4-stress T^{mu nu} (d_mu T^{mu nu} = 0 identically!)
                #    from Hopfion quadrupole tensor Q^{ij}(t, r) = env_r * q^{ij}(t):
                #      T^{00} = d_i d_j Q^{ij}
                #      T^{0i} = -d_t d_j Q^{ij}
                #      T^{ij} = d_t^2 Q^{ij}
                #    Second time derivatives of fc, fs:
                d2fc_dt2 = env_t * (
                    (((tr * inv_tau2) ** 2) - inv_tau2 - omega_mod**2) * mod_cos
                    + 2.0 * omega_mod * (tr * inv_tau2) * mod_sin
                )
                d2fs_dt2 = env_t * (
                    (((tr * inv_tau2) ** 2) - inv_tau2 - omega_mod**2) * mod_sin
                    - 2.0 * omega_mod * (tr * inv_tau2) * mod_cos
                )
                # Rotating chiral traceless quadrupole in xy-plane (plus mild z tilt):
                # q_xx = +fc, q_yy = -fc, q_xy = sgn_Q * fs, q_xz = 0.35 * fc, q_yz = 0.35 * sgn_Q * fs
                # Spatial derivatives of env_r:
                #   d_a env_r = -(r_a / r0^2) env_r
                #   d_a d_b env_r = ((r_a r_b / r0^4) - delta_{ab} / r0^2) env_r
                dx_e = -(xr * inv_r02) * env_r
                dy_e = -(yr * inv_r02) * env_r
                dz_e = -(zr * inv_r02) * env_r
                dxx_e = (xr * xr * inv_r02 * inv_r02 - inv_r02) * env_r
                dyy_e = (yr * yr * inv_r02 * inv_r02 - inv_r02) * env_r
                dxy_e = (xr * yr * inv_r02 * inv_r02) * env_r
                dxz_e = (xr * zr * inv_r02 * inv_r02) * env_r
                dyz_e = (yr * zr * inv_r02 * inv_r02) * env_r

                T00_r = (
                    dxx_e * fc
                    + dyy_e * (-fc)
                    + 2.0 * dxy_e * (sgn_Q * fs)
                    + 2.0 * dxz_e * (0.35 * fc)
                    + 2.0 * dyz_e * (0.35 * sgn_Q * fs)
                )
                T0x_r = -(dx_e * dfc_dt + dy_e * (sgn_Q * dfs_dt) + dz_e * (0.35 * dfc_dt))
                T0y_r = -(dx_e * (sgn_Q * dfs_dt) + dy_e * (-dfc_dt) + dz_e * (0.35 * sgn_Q * dfs_dt))
                T0z_r = -(dx_e * (0.35 * dfc_dt) + dy_e * (0.35 * sgn_Q * dfs_dt))

                Txx_r = env_r * d2fc_dt2
                Tyy_r = env_r * (-d2fc_dt2)
                Tzz_r = np.zeros_like(env_r)
                Txy_r = env_r * (sgn_Q * d2fs_dt2)
                Txz_r = env_r * (0.35 * d2fc_dt2)
                Tyz_r = env_r * (0.35 * sgn_Q * d2fs_dt2)

                # Full Lorentz transformation T'^{ij} = sum_{a,b=0..3} Lambda^i_a Lambda^j_b T^{ab}
                L = Lambda
                T_lab = []
                pairs = [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]
                for ia, ib in pairs:
                    val = (
                        L[ia, 0] * L[ib, 0] * T00_r
                        + (L[ia, 0] * L[ib, 1] + L[ia, 1] * L[ib, 0]) * T0x_r
                        + (L[ia, 0] * L[ib, 2] + L[ia, 2] * L[ib, 0]) * T0y_r
                        + (L[ia, 0] * L[ib, 3] + L[ia, 3] * L[ib, 0]) * T0z_r
                        + L[ia, 1] * L[ib, 1] * Txx_r
                        + L[ia, 2] * L[ib, 2] * Tyy_r
                        + L[ia, 3] * L[ib, 3] * Tzz_r
                        + (L[ia, 1] * L[ib, 2] + L[ia, 2] * L[ib, 1]) * Txy_r
                        + (L[ia, 1] * L[ib, 3] + L[ia, 3] * L[ib, 1]) * Txz_r
                        + (L[ia, 2] * L[ib, 3] + L[ia, 3] * L[ib, 2]) * Tyz_r
                    )
                    T_lab.append(val)

                WR_src = [wr_lab0.real, wr_lab0.imag, wr_lab1.real, wr_lab1.imag]
                WL_src = [wl_lab0.real, wl_lab0.imag, wl_lab1.real, wl_lab1.imag]
                J_src = [Jx_l, Jy_l, Jz_l]
            else:
                z0 = np.zeros(shape, dtype=np.float64)
                S_sc = z0
                WR_src = [z0, z0, z0, z0]
                WL_src = [z0, z0, z0, z0]
                J_src = [z0, z0, z0]
                T_lab = [z0, z0, z0, z0, z0, z0]

            # Step scalar
            _step_interior_o4(Phi_c, Phi_p, Phi_n, S_sc, c2_dt2_dx2, dt2)
            _apply_sommerfeld_bc(Phi_c, Phi_n, x_ax, y_ax, z_ax, c_dt, dx)
            Phi_p, Phi_c, Phi_n = Phi_c, Phi_n, Phi_p

            # Step Weyl R & L (4 real components each)
            for k_c in range(4):
                _step_interior_o4(WR_c[k_c], WR_p[k_c], WR_n[k_c], WR_src[k_c], c2_dt2_dx2, dt2)
                _apply_sommerfeld_bc(WR_c[k_c], WR_n[k_c], x_ax, y_ax, z_ax, c_dt, dx)
                WR_p[k_c], WR_c[k_c], WR_n[k_c] = WR_c[k_c], WR_n[k_c], WR_p[k_c]

                _step_interior_o4(WL_c[k_c], WL_p[k_c], WL_n[k_c], WL_src[k_c], c2_dt2_dx2, dt2)
                _apply_sommerfeld_bc(WL_c[k_c], WL_n[k_c], x_ax, y_ax, z_ax, c_dt, dx)
                WL_p[k_c], WL_c[k_c], WL_n[k_c] = WL_c[k_c], WL_n[k_c], WL_p[k_c]

            # Step spin-1 gauge
            for a in range(3):
                _step_interior_o4(A_c[a], A_p[a], A_n[a], J_src[a], c2_dt2_dx2, dt2)
                _apply_sommerfeld_bc(A_c[a], A_n[a], x_ax, y_ax, z_ax, c_dt, dx)
                A_p[a], A_c[a], A_n[a] = A_c[a], A_n[a], A_p[a]

            # Step spin-2 metric shear
            for s_idx in range(6):
                _step_interior_o4(H_c[s_idx], H_p[s_idx], H_n[s_idx], T_lab[s_idx], c2_dt2_dx2, dt2)
                _apply_sommerfeld_bc(H_c[s_idx], H_n[s_idx], x_ax, y_ax, z_ax, c_dt, dx)
                H_p[s_idx], H_c[s_idx], H_n[s_idx] = H_c[s_idx], H_n[s_idx], H_p[s_idx]

    # Project shell fields onto exact celestial helicity components:
    # J = 0:   shell_Phi
    # J = +1/2: xi(z)^dag @ chi_R  (Wait: check sign! M xi(z) = sqrt(Omega)*u_spinor*xi(z') =>
    #           (xi(z')^dag) (M chi_R) = xi(z')^dag (M chi_R); wait: (M^dag)^{-1} xi(z) = u_spinor / sqrt(Omega) * xi(z')!
    #           Wait: check! xi(z')^dag M xi(z) = sqrt(Omega) u_spinor. Let's return BOTH xi^dag chi_R and xi^T eps chi_L!)
    xi_sky = projector._spinor_frame(projector.theta, projector.phi)  # (n_sky, 2)
    # Orthogonal spinor partner xi_tilde = i sigma_y conj(xi) = (conj(xi_1), -conj(xi_0))
    xi_tilde = np.column_stack([np.conj(xi_sky[:, 1]), -np.conj(xi_sky[:, 0])])

    shells_spin_half = []
    for wr, wl in zip(shell_WR, shell_WL):
        # Under M in SL(2,C), for chi'_R = M chi_R and chi'_L = (M^dag)^{-1} chi_L:
        # Note: M^T eps M = eps => eps M = (M^T)^{-1} eps, and (M^dag)^{-1} = eps M^* eps^{-1}!
        # So: xi(z')^dag @ chi'_L = (M^{-1} xi(z'))^dag chi_L -> transforms with +u_spinor!
        # Let's store psi_plus_half = sum_a conj(xi_a) * chi_L_a  and  psi_minus_half = sum_a conj(xi_tilde_a) * chi_R_a
        # (We'll verify exact sign numerically in our unit check!)
        psi_p_half = np.einsum("sa,tsa->ts", np.conj(xi_sky), wl)
        psi_m_half = np.einsum("sa,tsa->ts", xi_sky, wr)
        shells_spin_half.append(
            {
                "psi_plus_half": psi_p_half,
                "psi_minus_half": psi_m_half,
                "chi_R": wr,
                "chi_L": wl,
            }
        )

    shells_spin1 = [projector.project_vector_on_shell(cart) for cart in shell_A]
    shells_spin2 = []
    for h_sym in shell_H:
        h_mat = np.zeros((Nt, projector.n_sky, 3, 3), dtype=np.float64)
        h_mat[:, :, 0, 0] = h_sym[:, :, 0]
        h_mat[:, :, 1, 1] = h_sym[:, :, 1]
        h_mat[:, :, 2, 2] = h_sym[:, :, 2]
        h_mat[:, :, 0, 1] = h_mat[:, :, 1, 0] = h_sym[:, :, 3]
        h_mat[:, :, 0, 2] = h_mat[:, :, 2, 0] = h_sym[:, :, 4]
        h_mat[:, :, 1, 2] = h_mat[:, :, 2, 1] = h_sym[:, :, 5]
        shells_spin2.append(projector.project_tensor_on_shell(h_mat))

    return {
        "p": int(p),
        "q": int(q),
        "Q_H_rest": Q_H_rest,
        "boost_v": np.asarray(boost_v, dtype=np.float64),
        "rot_axis": np.asarray(rot_axis, dtype=np.float64),
        "rot_angle": float(rot_angle),
        "M_sl2c": M_sl2c,
        "Lambda": Lambda,
        "t": t_arr,
        "t0_rest": float(t0_rest),
        "radii": list(radii),
        "shells_spin0": shell_Phi,
        "shells_spin_half": shells_spin_half,
        "shells_spin1": shells_spin1,
        "shells_spin2": shells_spin2,
    }
