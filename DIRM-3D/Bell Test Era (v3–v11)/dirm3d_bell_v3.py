"""
===============================================================
DIRM-3D BELL TEST v3
Spontaneous Vortex Correlations, 3-D Analyzers & hbar Sweep
===============================================================
"""

import numpy as np
import time
import json
import csv
import warnings
from dataclasses import dataclass
from scipy.fft import fftn, ifftn

warnings.filterwarnings("ignore")


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

CONFIG = {
    # Grid
    "N": 32,

    # Evolution
    "EVOLUTION_STEPS": 250,

    # Number of accepted vortex pairs
    "N_TRIALS_CHSH": 200,
    "N_CORR_PAIRS": 100,

    # Candidate detection
    "VORTEX_THRESHOLD_SIGMA": 1.5,
    "MIN_PAIR_DISTANCE": 5.0,
    "MAX_PAIR_DISTANCE": 15.0,

    # Pair tracking
    "TRACK_WINDOW": 12,
    "MAX_TRACK_DISPLACEMENT": 4.0,

    # Analyzer
    "N_CORR_ANGLES": 19,

    # hbar sweep
    "HBAR_VALUES": [
        -0.03,
        -0.01,
        0.00,
         0.01,
         0.03,
    ],

    # Statistics
    "BOOTSTRAP_SAMPLES": 3000,
    "RANDOM_SEED": 20260824,

    # Output
    "SAVE_RESULTS": True,
    "RESULT_JSON": "dirm3d_bell_v3_results.json",
    "RESULT_CSV": "dirm3d_bell_v3_summary.csv",
}


# ============================================================
# DIRM-3D DYNAMIC CORE
# ============================================================

class DIRM3D_QuantumV3:

    def __init__(self, N=32, hbar_eff=0.03):

        self.N = N
        self.hbar = hbar_eff

        self.p = {
            "alpha": 0.018,
            "beta": 0.48,
            "gamma": 0.012,
            "delta": 0.30,
            "kappa": 0.10,
            "adv": 0.06,
            "delta_T": 0.05,
            "G_eff": 0.05,
            "nu": 0.012,
            "epsilon": 0.18,
            "sigma": 0.14,
            "mu": 0.005,
            "tau": 0.12,
            "c_max": 0.3,
            "rho_td": 0.5,
            "S_floor": 0.001,
            "eta": 1e-8,
        }

        self.mp = {
            "M_diffusion": 0.0008,
            "M_cap": 8.5,
            "M_VEV": 0.5,
        }

        k = np.fft.fftfreq(N, d=1.0) * 2.0 * np.pi

        KX, KY, KZ = np.meshgrid(
            k, k, k, indexing="ij"
        )

        self.KX = KX
        self.KY = KY
        self.KZ = KZ

        self.K2 = KX**2 + KY**2 + KZ**2

        self.K2[0, 0, 0] = 1.0

        self.reset(0)

    def reset(self, seed=42):

        rng = np.random.default_rng(seed)
        N = self.N

        self.S_R = (
            0.5
            + 0.1 * (rng.random((N, N, N)) - 0.5)
        )

        self.S_I = (
            0.01
            * (rng.random((N, N, N)) - 0.5)
        )

        self.Ox = (
            0.05
            * (rng.random((N, N, N)) - 0.5)
        )

        self.Oy = (
            0.05
            * (rng.random((N, N, N)) - 0.5)
        )

        self.Oz = (
            0.05
            * (rng.random((N, N, N)) - 0.5)
        )

        self.S_R = np.maximum(
            self.S_R,
            self.p["S_floor"]
        )

        self.M = (
            self.mp["M_VEV"]
            * np.ones((N, N, N))
        )

        self.vx = np.zeros((N, N, N))
        self.vy = np.zeros((N, N, N))
        self.vz = np.zeros((N, N, N))

        self.t = 0

    @staticmethod
    def _lap3(F):

        return (
            np.roll(F, 1, 0)
            + np.roll(F, -1, 0)
            + np.roll(F, 1, 1)
            + np.roll(F, -1, 1)
            + np.roll(F, 1, 2)
            + np.roll(F, -1, 2)
            - 6.0 * F
        )

    def step(self):

        p = self.p

        S_R = self.S_R
        S_I = self.S_I

        Ox = self.Ox
        Oy = self.Oy
        Oz = self.Oz

        Oh = [
            fftn(Ox),
            fftn(Oy),
            fftn(Oz),
        ]

        psi = [
            Oh[0] / self.K2,
            Oh[1] / self.K2,
            Oh[2] / self.K2,
        ]

        for px in psi:
            px[0, 0, 0] = 0.0

        self.vx = np.real(
            ifftn(
                1j
                * (
                    self.KY * psi[2]
                    - self.KZ * psi[1]
                )
            )
        )

        self.vy = np.real(
            ifftn(
                1j
                * (
                    self.KZ * psi[0]
                    - self.KX * psi[2]
                )
            )
        )

        self.vz = np.real(
            ifftn(
                1j
                * (
                    self.KX * psi[1]
                    - self.KY * psi[0]
                )
            )
        )

        vmag = np.sqrt(
            self.vx**2
            + self.vy**2
            + self.vz**2
            + 1e-30
        )

        clip = np.minimum(
            1.0,
            p["c_max"] / vmag
        )

        self.vx *= clip
        self.vy *= clip
        self.vz *= clip

        Omag = np.sqrt(
            Ox**2
            + Oy**2
            + Oz**2
            + 1e-30
        )

        psi_mag = np.sqrt(
            S_R**2
            + S_I**2
            + 1e-30
        )

        psi_mag_safe = np.maximum(
            psi_mag,
            p["S_floor"]
        )

        lapSR = self._lap3(S_R)
        lapSI = self._lap3(S_I)

        dSR = (
            p["alpha"] * lapSR
            - p["beta"] * psi_mag**2 * S_R
            + p["gamma"]
            * (-np.log(psi_mag_safe))
            * S_R
            / psi_mag_safe
            + p["delta"] * Omag
            + p["kappa"] * Omag**2
        )

        dSR += self.hbar * lapSI

        gSx = (
            np.roll(S_R, -1, 0)
            - np.roll(S_R, 1, 0)
        ) / 2.0

        gSy = (
            np.roll(S_R, -1, 1)
            - np.roll(S_R, 1, 1)
        ) / 2.0

        gSz = (
            np.roll(S_R, -1, 2)
            - np.roll(S_R, 1, 2)
        ) / 2.0

        advection = (
            self.vx * gSx
            + self.vy * gSy
            + self.vz * gSz
        )

        dSR += p["adv"] * advection

        dSR *= (
            1.0
            / (1.0 + 0.07 * self.M)
        )

        dSI = (
            -self.hbar * lapSR
            + 0.1 * p["alpha"] * lapSI
        )

        dSI += (
            0.1
            * p["adv"]
            * advection
        )

        max_dSR = (
            0.5
            * np.maximum(
                S_R,
                p["S_floor"]
            )
        )

        dSR = np.clip(
            dSR,
            -max_dSR,
            max_dSR
        )

        dSI = np.clip(
            dSI,
            -2.0,
            2.0
        )

        dt_loc = (
            1.0
            / (
                1.0
                + p["rho_td"] * np.abs(psi_mag)
            )
        )

        d2x = (
            np.roll(S_R, -1, 0)
            + np.roll(S_R, 1, 0)
            - 2.0 * S_R
        )

        d2y = (
            np.roll(S_R, -1, 1)
            + np.roll(S_R, 1, 1)
            - 2.0 * S_R
        )

        d2z = (
            np.roll(S_R, -1, 2)
            + np.roll(S_R, 1, 2)
            - 2.0 * S_R
        )

        dOx = (
            p["nu"] * self._lap3(Ox)
            - p["epsilon"] * d2x
            - p["mu"] * Ox * Omag**2
        )

        dOy = (
            p["nu"] * self._lap3(Oy)
            - p["epsilon"] * d2y
            - p["mu"] * Oy * Omag**2
        )

        dOz = (
            p["nu"] * self._lap3(Oz)
            - p["epsilon"] * d2z
            - p["mu"] * Oz * Omag**2
        )

        velocity = (
            self.vx,
            self.vy,
            self.vz
        )

        dv = [[None] * 3 for _ in range(3)]

        for j in range(3):

            v = velocity[j]

            for ax in range(3):

                dv[j][ax] = (
                    np.roll(v, -1, ax)
                    - np.roll(v, 1, ax)
                ) / 2.0

        O_vec = (Ox, Oy, Oz)

        stretching = tuple(
            sum(
                O_vec[j] * dv[i][j]
                for j in range(3)
            )
            for i in range(3)
        )

        dOx += (
            p["sigma"]
            * stretching[0]
        )

        dOy += (
            p["sigma"]
            * stretching[1]
        )

        dOz += (
            p["sigma"]
            * stretching[2]
        )

        self.Ox = Ox + dOx * dt_loc
        self.Oy = Oy + dOy * dt_loc
        self.Oz = Oz + dOz * dt_loc

        self.S_R = np.maximum(
            S_R + dSR * dt_loc,
            p["S_floor"]
        )

        self.S_I = np.clip(
            S_I + dSI * dt_loc,
            -2.0,
            2.0
        )

        self.t += 1


def detect_vortices(sim):

    Om = np.sqrt(
        sim.Ox**2
        + sim.Oy**2
        + sim.Oz**2
    )

    threshold = (
        np.mean(Om)
        + CONFIG["VORTEX_THRESHOLD_SIGMA"]
        * np.std(Om)
    )

    mask = Om > threshold

    for ax in range(3):

        mask &= (
            Om >= np.roll(Om, 1, ax)
        )

        mask &= (
            Om >= np.roll(Om, -1, ax)
        )

    positions = np.argwhere(mask)

    vortices = []

    for pos in positions:

        x, y, z = pos

        vector = np.array([
            sim.Ox[x, y, z],
            sim.Oy[x, y, z],
            sim.Oz[x, y, z],
        ])

        magnitude = np.linalg.norm(vector)

        vortices.append({
            "position": pos.astype(float),
            "vector": vector,
            "magnitude": magnitude,
        })

    vortices.sort(
        key=lambda v: v["magnitude"],
        reverse=True
    )

    return vortices


def find_spontaneous_pair(sim):

    vortices = detect_vortices(sim)

    if len(vortices) < 2:
        return None

    min_d = CONFIG["MIN_PAIR_DISTANCE"]
    max_d = CONFIG["MAX_PAIR_DISTANCE"]

    for i in range(len(vortices)):

        for j in range(i + 1, len(vortices)):

            p1 = vortices[i]
            p2 = vortices[j]

            distance = np.linalg.norm(
                p1["position"]
                - p2["position"]
            )

            if min_d <= distance <= max_d:

                return {
                    "v1": p1,
                    "v2": p2,
                    "distance": distance,
                }

    return None


def analyzer_vector(theta, phi):

    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


def measure(vortex_vector, theta, phi):

    norm = np.linalg.norm(
        vortex_vector
    )

    if norm < 1e-12:
        return 0

    s = vortex_vector / norm

    n = analyzer_vector(
        theta,
        phi
    )

    value = np.dot(s, n)

    if value >= 0:
        return 1

    return -1


def chsh_settings():

    elevation = np.pi / 2.0

    return {
        "ab": (
            (0.0, 0.0),
            (elevation, np.pi / 8.0),
        ),

        "ab_prime": (
            (0.0, 0.0),
            (elevation, 3.0 * np.pi / 8.0),
        ),

        "a_prime_b": (
            (0.0, np.pi / 4.0),
            (elevation, np.pi / 8.0),
        ),

        "a_prime_b_prime": (
            (0.0, np.pi / 4.0),
            (elevation, 3.0 * np.pi / 8.0),
        ),
    }


def measure_chsh_pair(pair, setting_key):

    settings = chsh_settings()

    (theta_a, phi_a), (
        theta_b,
        phi_b
    ) = settings[setting_key]

    A = measure(
        pair["v1"]["vector"],
        theta_a,
        phi_a
    )

    B = measure(
        pair["v2"]["vector"],
        theta_b,
        phi_b
    )

    return A * B


def correlation_scan(pairs):

    n_angles = CONFIG["N_CORR_ANGLES"]

    deltas = np.linspace(
        0.0,
        np.pi,
        n_angles
    )

    results = []

    elevation = np.pi / 2.0

    for delta in deltas:

        products = []

        for pair in pairs:

            phi0 = np.random.uniform(
                0.0,
                2.0 * np.pi
            )

            phi1 = phi0 + delta

            A = measure(
                pair["v1"]["vector"],
                elevation,
                phi0
            )

            B = measure(
                pair["v2"]["vector"],
                elevation,
                phi1
            )

            products.append(
                A * B
            )

        if products:

            E = float(
                np.mean(products)
            )

        else:

            E = 0.0

        results.append({
            "delta_angle_rad": float(delta),
            "delta_angle_deg": float(
                np.degrees(delta)
            ),
            "E": E,
            "N": len(products),
        })

    return results


def bootstrap_chsh(
    correlation_dict,
    rng,
    samples=3000
):

    arrays = {}

    for key, values in correlation_dict.items():

        arrays[key] = np.asarray(
            values,
            dtype=float
        )

    if any(
        len(v) == 0
        for v in arrays.values()
    ):

        return {
            "S": np.nan,
            "CI_low": np.nan,
            "CI_high": np.nan,
        }

    S_values = []

    for _ in range(samples):

        E = {}

        for key, values in arrays.items():

            sample = rng.choice(
                values,
                size=len(values),
                replace=True
            )

            E[key] = np.mean(sample)

        S = abs(
            E["ab"]
            - E["ab_prime"]
            + E["a_prime_b"]
            + E["a_prime_b_prime"]
        )

        S_values.append(S)

    S_values = np.asarray(
        S_values
    )

    return {
        "S": float(np.mean(S_values)),
        "CI_low": float(
            np.percentile(
                S_values,
                2.5
            )
        ),
        "CI_high": float(
            np.percentile(
                S_values,
                97.5
            )
        ),
    }


def run_hbar_arm(
    hbar,
    rng,
    base_seed
):

    print()
    print("=" * 70)
    print(
        f"STARTING ARM: hbar_eff = {hbar:+.3f}"
    )
    print("=" * 70, flush=True)

    correlations = {
        "ab": [],
        "ab_prime": [],
        "a_prime_b": [],
        "a_prime_b_prime": [],
    }

    accepted_pairs = []

    seed = base_seed

    attempts = 0

    max_attempts = (
        CONFIG["N_TRIALS_CHSH"]
        * 50
    )

    while (
        len(accepted_pairs)
        < CONFIG["N_TRIALS_CHSH"]
    ):

        attempts += 1

        if attempts > max_attempts:

            print(
                "WARNING: Maximum attempts reached.",
                flush=True
            )

            break

        sim = DIRM3D_QuantumV3(
            N=CONFIG["N"],
            hbar_eff=hbar
        )

        sim.reset(seed)

        seed += 1

        for _ in range(
            CONFIG["EVOLUTION_STEPS"]
        ):

            sim.step()

        pair = find_spontaneous_pair(
            sim
        )

        if pair is None:
            continue

        accepted_pairs.append(pair)

        setting_keys = [
            "ab",
            "ab_prime",
            "a_prime_b",
            "a_prime_b_prime",
        ]

        index = (
            len(accepted_pairs) - 1
        ) % 4

        key = setting_keys[index]

        product = measure_chsh_pair(
            pair,
            key
        )

        correlations[key].append(
            product
        )

        if (
            len(accepted_pairs) % 20
            == 0
        ):

            print(
                f"  Accepted pairs: "
                f"{len(accepted_pairs)}/"
                f"{CONFIG['N_TRIALS_CHSH']}",
                flush=True
            )

    E = {}

    for key, values in correlations.items():

        if values:

            E[key] = float(
                np.mean(values)
            )

        else:

            E[key] = np.nan

    if all(
        np.isfinite(v)
        for v in E.values()
    ):

        S = abs(
            E["ab"]
            - E["ab_prime"]
            + E["a_prime_b"]
            + E["a_prime_b_prime"]
        )

    else:

        S = np.nan

    bootstrap = bootstrap_chsh(
        correlations,
        rng,
        CONFIG["BOOTSTRAP_SAMPLES"]
    )

    corr_scan = correlation_scan(
        accepted_pairs[
            :CONFIG["N_CORR_PAIRS"]
        ]
    )

    print()
    print(
        f"hbar = {hbar:+.3f}"
    )

    for key in correlations:

        print(
            f"  {key:15s}: "
            f"E = {E[key]: .4f} "
            f"N = {len(correlations[key])}"
        )

    print(
        f"  CHSH S = {S:.4f}"
    )

    print(
        f"  Bootstrap mean = "
        f"{bootstrap['S']:.4f}"
    )

    print(
        f"  95% CI = "
        f"[{bootstrap['CI_low']:.4f}, "
        f"{bootstrap['CI_high']:.4f}]"
    )

    if S > 2.0:

        print(
            "  *** S > 2 OBSERVED ***"
        )

    else:

        print(
            "  No CHSH violation observed."
        )

    return {
        "hbar": hbar,
        "S": S,
        "E": E,
        "counts": {
            k: len(v)
            for k, v in correlations.items()
        },
        "bootstrap": bootstrap,
        "correlation_scan": corr_scan,
        "n_pairs": len(accepted_pairs),
        "attempts": attempts,
    }


def main():

    start_time = time.time()

    print()
    print("=" * 70)
    print("DIRM-3D BELL TEST v3")
    print("SPONTANEOUS VORTEX CORRELATIONS")
    print("=" * 70)

    print()
    print("Configuration:")
    print(
        f"  Grid:              "
        f"{CONFIG['N']}^3"
    )

    print(
        f"  Evolution steps:   "
        f"{CONFIG['EVOLUTION_STEPS']}"
    )

    print(
        f"  CHSH pairs / arm:  "
        f"{CONFIG['N_TRIALS_CHSH']}"
    )

    print(
        f"  Correlation pairs: "
        f"{CONFIG['N_CORR_PAIRS']}"
    )

    print(
        "  hbar values:       "
        + str(CONFIG["HBAR_VALUES"])
    )

    print()

    master_rng = np.random.default_rng(
        CONFIG["RANDOM_SEED"]
    )

    results = []

    for index, hbar in enumerate(
        CONFIG["HBAR_VALUES"]
    ):

        arm_seed = (
            CONFIG["RANDOM_SEED"]
            + index * 100000
        )

        arm_rng = np.random.default_rng(
            arm_seed
        )

        result = run_hbar_arm(
            hbar=hbar,
            rng=arm_rng,
            base_seed=arm_seed
        )

        results.append(result)

    print()
    print("=" * 70)
    print("DIRM-3D BELL TEST v3 — FINAL SUMMARY")
    print("=" * 70)

    print()

    print(
        f"{'hbar':>8} "
        f"{'S':>10} "
        f"{'CI low':>10} "
        f"{'CI high':>10} "
        f"{'pairs':>8}"
    )

    print("-" * 55)

    for result in results:

        b = result["bootstrap"]

        print(
            f"{result['hbar']:>8.3f} "
            f"{result['S']:>10.4f} "
            f"{b['CI_low']:>10.4f} "
            f"{b['CI_high']:>10.4f} "
            f"{result['n_pairs']:>8}"
        )

    valid = [
        r for r in results
        if np.isfinite(r["S"])
    ]

    if valid:

        best = max(
            valid,
            key=lambda r: r["S"]
        )

        print()
        print(
            f"Maximum observed S: "
            f"{best['S']:.4f}"
        )

        print(
            f"at hbar_eff = "
            f"{best['hbar']:+.3f}"
        )

        if best["S"] > 2.0:

            print()
            print(
                "*** POTENTIAL CHSH VIOLATION ***"
            )

            print(
                "This is NOT evidence of physical "
                "quantum nonlocality by itself."
            )

            print(
                "The result requires independent "
                "validation against numerical artifacts."
            )

        else:

            print()
            print(
                "No CHSH violation observed "
                "in the parameter sweep."
            )

    if CONFIG["SAVE_RESULTS"]:

        output = {
            "experiment": (
                "DIRM-3D Bell Test v3"
            ),
            "timestamp": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "config": CONFIG,
            "results": results,
        }

        with open(
            CONFIG["RESULT_JSON"],
            "w"
        ) as f:

            json.dump(
                output,
                f,
                indent=2
            )

        with open(
            CONFIG["RESULT_CSV"],
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "hbar",
                "S",
                "CI_low",
                "CI_high",
                "E_ab",
                "E_ab_prime",
                "E_a_prime_b",
                "E_a_prime_b_prime",
                "N_pairs",
                "attempts",
            ])

            for result in results:

                b = result["bootstrap"]
                E = result["E"]

                writer.writerow([
                    result["hbar"],
                    result["S"],
                    b["CI_low"],
                    b["CI_high"],
                    E["ab"],
                    E["ab_prime"],
                    E["a_prime_b"],
                    E["a_prime_b_prime"],
                    result["n_pairs"],
                    result["attempts"],
                ])

        print()
        print(
            f"Results saved to:"
        )

        print(
            f"  {CONFIG['RESULT_JSON']}"
        )

        print(
            f"  {CONFIG['RESULT_CSV']}"
        )

    elapsed = (
        time.time()
        - start_time
    )

    print()
    print("=" * 70)

    print(
        f"TOTAL RUNTIME: "
        f"{elapsed / 60.0:.2f} minutes"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
