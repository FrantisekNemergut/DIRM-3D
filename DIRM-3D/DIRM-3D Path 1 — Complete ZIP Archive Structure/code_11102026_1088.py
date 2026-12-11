"""
fig1_potential.py — V(R): Classical vs Monte Carlo comparison
"""
import numpy as np, matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid')

# Data
R = np.array([1, 2, 3, 4])
V_classical = np.array([0.321, 0.165, 0.109, 0.079])
Vmc = np.array([0.412, 0.305, 0.278, 0.272])
Vmc_err = np.array([0.022, 0.028, 0.035, 0.042])

# Fits
R_fine = np.linspace(0.8, 4.2, 100)
V_cl_fit = 0.32/R_fine
V_mc_fit = 0.41/R_fine + 0.163*R_fine

fig, ax = plt.subplots(figsize=(5, 4))
ax.errorbar(R, V_classical, fmt='o--', color='#20639B', capsize=4, label='Classical')
ax.errorbar(R, Vmc, yerr=Vmc_err, fmt='s-', color='#E63946', capsize=4, label='Monte Carlo')
ax.plot(R_fine, V_cl_fit, '--', color='#20639B', alpha=0.5, label='$V \\propto 1/R$')
ax.plot(R_fine, V_mc_fit, '-', color='#E63946', alpha=0.5, label='$V = A/R + \\sigma R$')
ax.set_xlabel('Separation $R$ [lattice units]')
ax.set_ylabel('Potential $V(R)$ [lattice units]')
ax.legend()
ax.set_title('Classical vs Monte Carlo Potential')
plt.tight_layout()
plt.savefig('fig1_potential.pdf')
print("Saved fig1_potential.pdf")
