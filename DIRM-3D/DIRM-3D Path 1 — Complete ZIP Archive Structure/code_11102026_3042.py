"""
DIRM-3D SU(3) Classical Time Evolution
Single-trajectory gauge dynamics — Path 1 Comparison
"""
import numpy as np, argparse, yaml

def su3_identity(): return np.eye(3, dtype=complex)

class ClassicalGaugeDynamics:
    def __init__(self, L: int, beta: float, seed: int=20260922):
        self.L = L
        self.beta = beta
        self.rng = np.random.default_rng(seed)
        shape = (L, L, L)
        self.U = [np.zeros(shape + (3,3), dtype=complex) for _ in range(3)]
        self.Pi = [np.zeros(shape + (3,3), dtype=complex) for _ in range(3)]
        for mu in range(3):
            for idx in np.ndindex(shape):
                self.U[mu][idx] = su3_identity()

    def plaquette(self, x, mu, nu):
        L = self.L
        xmn = list(x)
        xmu = tuple((xmn[i] + (i==mu)) % L for i in range(3))
        xnu = tuple((xmn[i] + (i==nu)) % L for i in range(3))
        return np.trace(self.U[mu][x] @ self.U[nu][xmu] @
                        self.U[mu][xnu].conj().T @ self.U[nu][x].conj().T)

    def force(self, x, mu):
        L = self.L
        F = np.zeros((3,3), dtype=complex)
        for nu in range(3):
            if nu == mu: continue
            for s in [-1, 1]:
                nb = list(x)
                nb[nu] = (nb[nu] + s) % L
                P = self.plaquette(x, mu, nu)
                F += self.beta/3 * P * self.U[mu][x].conj().T / (2j)
        return F - F.conj().T

    def step(self, dt=0.01):
        L = self.L
        for x in np.ndindex((L, L, L)):
            for mu in range(3):
                F = self.force(x, mu)
                self.Pi[mu][x] += dt * F
                dU = 1j * dt * self.Pi[mu][x] @ self.U[mu][x]
                self.U[mu][x] += dU

    def measure_wilson(self, R, T):
        L = self.L
        x0 = (L//2, L//2, L//2)
        W = np.eye(3, dtype=complex)
        x = list(x0)
        for _ in range(R):
            W = W @ self.U[0][tuple(x)]
            x[0] = (x[0] + 1) % L
        for _ in range(T):
            W = W @ self.U[1][tuple(x)]
            x[1] = (x[1] + 1) % L
        return np.trace(W)/3.0

    def run(self, steps: int, Rmax: int=4):
        results = {f"W{R}T4": [] for R in range(1, Rmax+1)}
        for t in range(steps):
            self.step()
            if t % 100 == 0:
                for R in range(1, Rmax+1):
                    results[f"W{R}T4"].append(self.measure_wilson(R, 4).real)
        return {k: (np.mean(v), np.std(v)/np.sqrt(len(v))) for k,v in results.items()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sim = ClassicalGaugeDynamics(L=cfg['lattice']['L'], beta=cfg['action']['beta'],
                                  seed=cfg['simulation']['seed'])
    res = sim.run(steps=cfg['simulation']['measurement_sweeps'])
    print("Classical Trajectory Results:")
    for k,v in res.items():
        print(f"  {k}: {v[0]:.4f} ± {v[1]:.4f}")

if __name__ == "__main__":
    main()
