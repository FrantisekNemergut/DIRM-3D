"""
DIRM-3D SU(3) Monte Carlo — Wilson Gauge Action
Path 1: Confinement Study
"""
from __future__ import annotations
import numpy as np, yaml, json, argparse, hashlib
from typing import Dict, Tuple

# SU(3) helper functions
def su3_identity() -> np.ndarray:
    return np.eye(3, dtype=complex)

def su3_uniform_random(rng: np.random.Generator, eps: float=0.1) -> np.ndarray:
    """Near SU(3) matrix for Metropolis updates; projected back to SU(3)."""
    H = rng.normal(0, eps, (3,3)) + 1j*rng.normal(0, eps, (3,3))
    H = H + H.conj().T - np.eye(3)*(H.diagonal().mean())
    U, _ = np.linalg.qr(np.eye(3) + 1j*H)
    return U / np.linalg.det(U)**(1/3)

def plaquette(U: np.ndarray, x: Tuple[int,int,int], mu: int, nu: int, L: int) -> complex:
    """Compute 1×1 plaquette at x, plane mu-nu."""
    xmn = list(x)
    xmu = tuple((xmn[i] + (i==mu)) % L for i in range(3))
    xnu = tuple((xmn[i] + (i==nu)) % L for i in range(3))
    U1 = U[mu][x]
    U2 = U[nu][xmu]
    U3 = U[mu][xnu].conj().T
    U4 = U[nu][x].conj().T
    return np.trace(U1 @ U2 @ U3 @ U4)

def wilson_loop(U: np.ndarray, R: int, T: int, x0: Tuple[int,int,int],
                mu: int=0, nu: int=1, L: int=8) -> complex:
    """Rectangular Wilson loop W(R,T)."""
    path = []
    x = list(x0)
    for _ in range(R):
        path.append((mu, tuple(x)))
        x[mu] = (x[mu] + 1) % L
    for _ in range(T):
        path.append((nu, tuple(x)))
        x[nu] = (x[nu] + 1) % L
    for _ in range(R):
        path.append((mu, tuple(x)))
        x[mu] = (x[mu] - 1) % L
    for _ in range(T):
        path.append((nu, tuple(x)))
        x[nu] = (x[nu] - 1) % L
    W = np.eye(3, dtype=complex)
    for mu_idx, pos in path:
        W = W @ U[mu_idx][pos]
    return np.trace(W) / 3.0

class SU3MonteCarlo:
    def __init__(self, L: int, beta: float, seed: int=20260922):
        self.L = L
        self.beta = beta
        self.rng = np.random.default_rng(seed)
        shape = (L, L, L)
        self.U = [np.zeros(shape + (3,3), dtype=complex) for _ in range(3)]
        for mu in range(3):
            for idx in np.ndindex(shape):
                self.U[mu][idx] = su3_identity()

    def action(self) -> float:
        S = 0.0
        L = self.L
        for x in np.ndindex((L, L, L)):
            for mu in range(3):
                for nu in range(mu+1, 3):
                    S += self.beta/3 * (1 - plaquette(self.U, x, mu, nu, L).real/3.0)
        return S

    def sweep(self, n_hits: int=3):
        L = self.L
        for x in np.ndindex((L, L, L)):
            for mu in range(3):
                for _ in range(n_hits):
                    U_old = self.U[mu][x].copy()
                    U_prop = su3_uniform_random(self.rng)
                    self.U[mu][x] = U_prop @ U_old
                    dS = self._delta_action(x, mu, U_old, self.U[mu][x])
                    if dS > 0 and self.rng.random() > np.exp(-dS):
                        self.U[mu][x] = U_old

    def _delta_action(self, x: Tuple[int,int,int], mu: int, U_old: np.ndarray,
                      U_new: np.ndarray) -> float:
        L = self.L
        dS = 0.0
        for nu in range(3):
            if nu == mu: continue
            for s in [-1, 1]:
                nb = list(x)
                nb[nu] = (nb[nu] + s) % L
                P_old = plaquette(self.U, x, mu, nu, L)
                self.U[mu][x] = U_new
                P_new = plaquette(self.U, x, mu, nu, L)
                dS += self.beta/3 * ((1 - P_new.real/3.0) - (1 - P_old.real/3.0))
                self.U[mu][x] = U_old
        return dS

    def measure_wilson(self, R: int, T: int) -> complex:
        L = self.L
        x0 = (L//2, L//2, L//2)
        return wilson_loop(self.U, R, T, x0, 0, 1, L)

    def run(self, therm: int, meas: int, interval: int=10, Rmax: int=4) -> Dict:
        print(f"Thermalizing {therm} sweeps...")
        for _ in range(therm):
            self.sweep()
        print("Thermalization complete.")
        results = {f"W{R}T{T}": [] for R in range(1, Rmax+1) for T in range(1, 5)}
        for m in range(meas):
            self.sweep(interval)
            for R in range(1, Rmax+1):
                for T in range(1, 5):
                    W = self.measure_wilson(R, T)
                    results[f"W{R}T{T}"].append(W.real)
            if (m+1) % 1000 == 0:
                print(f"  Measurement {m+1}/{meas}")
        return {k: (np.mean(v), np.std(v)/np.sqrt(len(v))) for k,v in results.items()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sim = SU3MonteCarlo(L=cfg['lattice']['L'], beta=cfg['action']['beta'],
                        seed=cfg['simulation']['seed'])
    res = sim.run(therm=cfg['simulation']['thermalization_sweeps'],
                  meas=cfg['simulation']['measurement_sweeps'],
                  interval=cfg['simulation']['measure_interval'])
    print("\nResults:")
    for k,v in res.items():
        print(f"  {k}: {v[0]:.4f} ± {v[1]:.4f}")

if __name__ == "__main__":
    main()
