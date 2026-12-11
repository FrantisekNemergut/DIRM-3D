"""
fig3_creutz_ratios.py — Creutz ratios vs R
"""
import numpy as np, matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid')

R = np.array([2, 3])
chi8 = np.array([0.42, 0.38])
chi12 = np.array([0.45, 0.41])
lit = np.array([0.481, 0.460])

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(R, chi8, 'o--', label=r'$8^3$', color='#F4A261')
ax.plot(R, chi12, 's-', label=r'$12^3$', color='#2A9D8F')
ax.plot(R, lit, 'k:', label='Literature', alpha=0.6)
ax.set_xlabel('$R$')
ax.set_ylabel('Creutz Ratio $\chi(R)$')
ax.legend()
ax.set_title('Finite-Volume Creutz Ratios')
plt.tight_layout()
plt.savefig('fig3_creutz_ratios.pdf')
print("Saved fig3_creutz_ratios.pdf")
