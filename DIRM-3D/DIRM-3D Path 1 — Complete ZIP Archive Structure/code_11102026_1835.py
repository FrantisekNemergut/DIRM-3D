"""
analysis_potential.py — Fit V(R) = A/R - σR + B and extract string tension
"""
import numpy as np, csv

def fit_potential(R, V, V_err):
    X = np.column_stack([1/R, -R, np.ones_like(R)])
    W = np.diag(1.0/V_err**2)
    XT_W = X.T @ W
    cov = np.linalg.inv(XT_W @ X)
    A, sigma, B = cov @ XT_W @ V
    A_err, sigma_err, B_err = np.sqrt(np.diag(cov))
    V_fit = A/R - sigma*R + B
    chi2 = np.sum(((V - V_fit)/V_err)**2)
    return {
        'A': (A, A_err),
        'sigma': (sigma, sigma_err),
        'B': (B, B_err),
        'chi2_dof': chi2 / (len(R) - 3),
        'V_fit': V_fit
    }

def load_data(path):
    R, V, Verr = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            R.append(int(row['R']))
            V.append(float(row['V']))
            Verr.append(float(row['V_err']))
    return np.array(R), np.array(V), np.array(Verr)

print("=" * 60)
print("DIRM-3D Path 1 — Potential Fit & String Tension")
print("=" * 60)

print("\n--- CLASSICAL Trajectory ---")
Rc, Vc, Ec = load_data('../data/wilson_loops_classical_beta5.7_L8.csv')
res_c = fit_potential(Rc, Vc, Ec)
print(f"  V(R) = {res_c['A'][0]:.3f}/R - {res_c['sigma'][0]:.3f}R + {res_c['B'][0]:.3f}")
print(f"  σ = {res_c['sigma'][0]:.4f} ± {res_c['sigma'][1]:.4f} a⁻²")
print(f"  χ²/d.o.f. = {res_c['chi2_dof']:.3f}")

print("\n--- MONTE CARLO ---")
Rm, Vm, Em = load_data('../data/wilson_loops_mc_beta5.7_L8.csv')
res_m = fit_potential(Rm, Vm, Em)
print(f"  V(R) = {res_m['A'][0]:.3f}/R + {res_m['sigma'][0]:.3f}R + {res_m['B'][0]:.3f}")
print(f"  σ = {res_m['sigma'][0]:.4f} ± {res_m['sigma'][1]:.4f} a⁻²")
print(f"  χ²/d.o.f. = {res_m['chi2_dof']:.3f}")
print(f"\n  Literature: a²σ = 0.1567(10)")
print(f"  This work:  a²σ = {res_m['sigma'][0]:.4f} ± {res_m['sigma'][1]:.4f}")
print("\nDone.")
