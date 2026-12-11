"""
fig4_deconfinement.py — Deconfinement transition
"""
import numpy as np, matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid')

T_ratio = np.array([0.5, 0.9, 1.0, 1.1, 1.5])
creutz = np.array([0.42, 0.41, 0.32, 0.22, 0.20])

fig, ax = plt.subplots(figsize=(5, 4))
ax.axvline(1.0, color='gray', linestyle=':', label='$T=T_c$')
ax.plot(T_ratio, creutz, 'o-', color='#9B5DE5', markersize=7)
ax.set_xlabel('$T / T_c$')
ax.set_ylabel('Creutz $\chi(2)$')
ax.legend()
ax.set_title('Deconfinement Transition')
plt.tight_layout()
plt.savefig('fig4_deconfinement.pdf')
print("Saved fig4_deconfinement.pdf")
