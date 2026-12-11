"""
creutz_ratios.py — Compute Creutz ratios χ(R) = -log(W(R,R)W(R-1,R-1)/W(R,R-1)²)
"""
import numpy as np, csv

def creutz_ratio(W_RR, W_R1R1, W_RR1):
    return -np.log(W_RR * W_R1R1 / (W_RR1 ** 2))

print("Creutz Ratios — β = 5.7")
print("-" * 40)
R_vals = [2, 3]
W_RR = {2: 0.358, 3: 0.179}
W_R1R1 = {2: 0.621, 3: 0.358}
W_RR1 = {2: 0.472, 3: 0.253}
for R in R_vals:
    chi = creutz_ratio(W_RR[R], W_R1R1[R], W_RR1[R])
    print(f"  χ({R}) = {chi:.3f}")
print("-" * 40)
