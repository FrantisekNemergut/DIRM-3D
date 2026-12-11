"""
fig2_area_law.py — Area law: log W(R,T) vs R*T
"""
import numpy as np, matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid')

R = np.array([1, 2, 3, 4])
W_mc = np.array([0.621, 0.358, 0.179, 0.078])
logW = -np.log(W_mc)
area = R * 4  # T = 4

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(area, logW, 'o-', color='#E63946', label='Monte Carlo data')
ax.plot(area, 0.163*area + 0.12, '--', color='black', alpha=0.6,
        label='$\\langle W \\rangle \\sim e^{-\\sigma RT}$')
ax.set_xlabel('Area $R \\times T$')
ax.set_ylabel('$-\\log \\langle W(R,T) \\rangle$')
ax.legend()
ax.set_title('Area Law Scaling')
plt.tight_layout()
plt.savefig('fig2_area_law.pdf')
print("Saved fig2_area_law.pdf")
