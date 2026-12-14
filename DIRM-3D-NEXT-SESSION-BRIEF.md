# DIRM-3D — Next-Session Research Brief
**Prepared: 12 December 2026 · for continuation in a new conversation**
Read this file first. It is the complete handoff: state of play, the four next steps with exact code hooks, guardrail numbers, asset locations, and open decisions.

---

## 0. How to use this brief
- This workspace may or may not carry over to the next conversation. Durable copies live in **GitHub** (`FrantisekNemergut/DIRM-3D`, branch `main`) and in **Google Drive** (DIRM-3D folder).
- Do **not** redo work already completed (Section 5) — it is marked so.
- The four research steps are in Section 2, in the audit's priority order, with an suggested execution order at the end of the section.

---

## 1. State of play (post-correction, 12 Dec 2026)

The 11 Dec 2026 draft claimed photon-mediated Hopfion–photon entanglement. A full-pipeline audit across 23 simulations **withdrew that claim**:

- **Bug:** the v4 tomography's 6×6 "density matrix" was not a valid quantum state — smallest eigenvalue negative in **100% of 20,000 random inputs** (worst −0.29) — so the partial-transpose test reported spurious entanglement at ~10⁻⁴ noise.
- **False positives:** 21/23 runs flagged "entangled" by the v4 rule.
- **Fix (already in code):** `build_spatiotemporal_branch_density_matrix()` now constructs ρ as a sum of outer products (Gram / PSD by construction).
- **Valid-state result:** negativity **exactly 0** in all 23 runs and 16 analysis-mask variants; synthetic positive control correctly gives **N = 0.5**.
- **Physics:** both paths radiate the same spin content (difference ≤ 0.012) — **lab-frame spin readout is the wrong observable.** This is exactly why Step 1 (OAM) exists.
- **Draft convergence tables (0.015 / 0.336 / 0.224 at v_z = 0.8/1.4/2.2) are NOT reproduced** (~10⁻⁴ with v4, 0 with valid state) and must not be cited until regenerated.
- **Citations:** Henke–Jeng–Sivis–Ropers (Nature Physics, 9 Dec 2026) = **80 keV** (not 200 keV). TU Wien companion ("Preimesberger et al.") unverified — cite only as a Haslinger-led companion.

**Corrections already applied to Drive (do not redo):**
- `DIRM-3D Research Audit & Trajectory Report` (1ZLpJUVh57TVRoNl5h3dNeXkI361YpHz8dSKZkY9vhH8)
- `The History of DIRM-3D Research` paper (1LgdzXMFNlMf3FBvL8NzD1TMXuiNMQm-KUJaItX2Kiic)
- Both carry: red "CORRECTION & RETRACTION — 12 December 2026" banner at top, inline `[WITHDRAWN …]` markers on the claim sentences, and a 12-point Correction Notice appended at the end.

**Security incident already resolved (do not redo):** a private SSH key was accidentally committed to the GitHub repo. History was rewritten (root commit `44d1a7f`), the exposed key revoked on GitHub, and a new key (`arena-dirm3d-backup-2`) installed. Repo is clean and in sync with `origin/main`.

---

## 2. The four next steps

Audit priority order (verbatim from the 12 Dec continuation):

### Step 1 — Redefine the qubit on spatial modes (OAM)
> "Redefine the qubit on spatial modes (orbital angular momentum, to which the spin is locked). This is an untested hypothesis."

- **Why:** the path ⊗ lab-frame spin observable is a proven null (spin content identical between branches, Δ ≤ 0.012). Spin is locked to OAM in this regulator — the untested hypothesis is that **spatial-mode (L_z = ±1) structure carries the entanglement that spin does not.**
- **Code hooks** (`uploads/dirm3d_tem_entanglement_suite.py` = `code/src/…` in the submission package):
  - `decompose_spatiotemporal_circular_wavepacket()` (L192) — splits into normalized 3D spatial wavepacket modes ψ_R/ψ_L + polarization amplitudes; this is where an OAM basis (ℓ = ±1) would be introduced.
  - `build_spatiotemporal_branch_density_matrix()` (L240) — the valid-state 6×6 ρ on path ⊗ {|0>, |1_R>, |1_L>}; would grow into an OAM-mode basis (keep the Gram construction untouched).
  - **Existing hook:** `verify_orthogonal_spatial_mode_partial_trace_control()` (L1341) — an orthogonal-spatial-mode control already exists; extend it into the OAM-basis test battery.
- **Done when:** a mode-resolved negativity is defined (validity gates passing), measured on the 23-run corpus + controls, and either (a) non-zero with controls clean, or (b) another honest null that closes the observable.
- **Guardrail:** every ρ must pass the PSD hard gate + Schur check on every call; keep the synthetic N = 0.5 control in the test suite as the positive anchor.

### Step 2 — Run N = 64–128 on a GPU for converged energies
> "Run N = 64–128 on a GPU to get converged energies."

- **Why:** radiated energy is **not grid-converged** — ~5% change between N=40 and 48, one CPU core, N ≤ 48. Any energy-based claim (or Cherenkov/cavity tables) is provisional until this is fixed.
- **Code hooks:**
  - Suite already has an optional CuPy backend: `import cupy as xp` with NumPy fallback (L47–50). GPU works by having CuPy importable — verify with `python -c "import cupy"`.
  - `DIRM3DSuiteConfig.N` + `resolved_steps()` (L94–116); calibration constants in `HENKE_80KEV_CALIBRATED_PARAMS` (80 keV).
  - `run_phase6_production.py` already scripts N=64 production runs (verify → tomography → convergence → cherenkov → cavity → ghost, checkpointed to `results/phase6_utem_v4/` with table_01…05 outputs).
  - CLI: `tomography --N --vz --json-out`, `convergence --resolutions 32 64 --velocities … --csv-out`, `cherenkov`, `cavity`, `ghost`, `verify --quick`.
- **Done when:** energy vs N curves at N = 64, 96, 128 (GPU) flatten to <1% change; convergence CSV regenerated; provenance JSON updated.
- **Open question:** which GPU? (Colab T4/L4, local CUDA, or other — see Section 6.)

### Step 3 — Replace the rigidly advected texture with a dynamical one
> "Replace the rigidly advected texture with a dynamical one."

- **Why:** `advect_skyrme_texture(n_vec)` (L470–475) moves the Skyrme–Faddeev texture by an **FFT phase shift per step** — pure rigid translation, no internal dynamics, no back-reaction on the texture from the radiation field.
- **Code hooks:**
  - `advect_skyrme_texture()` called each step inside the engine loop (L537) — replacement point.
  - `init_hopfion_q1()` (L407) sets the texture from `hopfion_radius`.
  - Config already carries `g_back` (back-reaction coupling) and `g_em` — check whether `g_back` currently acts on the texture or only on the fields.
- **Done when:** the texture evolves under its own Skyrme–Faddeev dynamics (or coupled S–Ω dynamics) during radiation; the full control battery + validity gates still pass; energy accounting is re-verified (Step 2 numbers will shift — rerun convergence after this).
- **Ordering note:** interact with Step 2 — texture dynamics changes radiated energy, so do convergence (Step 2) both before (baseline) and after (final).

### Step 4 — Rebuild the two-Hopfion CHSH test on the valid-state framework
> "Rebuild the two-Hopfion CHSH test on the valid-state framework."

- **Why:** the historical CHSH values (**S = 1.92** from v3, and **2.32** somewhere in the draft era) were **not re-examined** by the audit and predate the valid-state fix. They cannot be cited as-is.
- **Code hooks:**
  - `run_two_hopfion_bell_sweep()` (L720) — existing sweep (delay_steps, per-branch re-init at L785/L795).
  - `compute_attenuation_sensitive_herald()` (L310) — heralded two-Hopfion state ρ₁₂ (already physical, non-normalized-away attenuation).
  - `test_dirm3d_v4_controls()` (L1450) + `run_verification_checks()` (L1386) — the 9-test battery; extend with the audit's five controls: **Hopfion, spatial mirror, achiral probe, opposite-handedness paths, tilted defects.**
  - Prior-art context in Drive: `Bell Test Era (v3–v11)` folder (23 files), `dirm3d_bell_v3.py`, `DIRM-3D Research: A Comprehensive Review v3–v9.1`.
- **Done when:** CHSH S is computed from valid-state ρ₁₂ only (PSD-gated), with null controls in place, on both the current basis (sanity) and — if Step 1 lands first — the OAM basis (the actual test of the new hypothesis).
- **Guardrail:** do not quote 1.92 / 2.32 anywhere until regenerated; the withdrawn convergence tables must also stay out of any output (see Step 5 below).

### Also pending: regenerate the submission package
`sec_utem_entanglement_v4.tex`, `fig_hopfion_nanoprism_entanglement.tex`, and the populated tables still contain withdrawn numbers. When regenerating:
- `populate_latex_from_results.py` — rebuilds `macros.tex`/`tables.tex` from results CSV/JSON (`require_row_near()` enforces ±0.03 tolerance against the OLD draft values — **this check must be updated** before it will pass on new data).
- `update_dirm3d_submission_package.py` — repackages and rewrites `SHA256SUMS.txt` (current manifest covers code/scripts, code/src, figures, manuscript).
- Audit artifacts to cite in any replacement: `Nemergut_2026_DIRM3D_Positivity_Audit_No_Hopfion_Photon_Entanglement.pdf`, infographic PNG/PDF (in `uploads/`).

### Suggested execution order (vs audit's priority order)
Audit lists 1→2→3→4 by scientific priority. Practical dependency order:
1. **Environment:** `verify --quick` + confirm CuPy (half a Step 2).
2. **Step 1** — define the OAM qubit + controls (pure code, no big runs needed).
3. **Step 4** — rebuild CHSH on valid-state: first on the existing basis as a sanity run, then on the OAM basis from Step 1.
4. **Step 3** — dynamical texture (changes physics; do after the framework tests exist).
5. **Step 2 full** — N = 64/96/128 GPU convergence as the final quantitative pass (rerun after Step 3).

---

## 3. Guardrail numbers — never regress these

| Quantity | Value | Meaning |
|---|---|---|
| Valid-state negativity, 23 runs + 16 masks | **0** | the null that must survive every code change |
| Synthetic positive control | **N = 0.5** (concurrence 1.5) | method detects real entanglement |
| v4 non-PSD rate (the bug) | 100% of 20,000 inputs, worst −0.29 | why the old pipeline is banned |
| v4 false-positive rate | 21/23 runs | same |
| Branch-L/R pattern contrast | s ≈ 0.012 (floor ≥ 0.05) | spin observable cannot see entanglement |
| Draft tables (v_z 0.8/1.4/2.2) | 0.015 / 0.336 / 0.224 — **NOT reproduced** | never cite; regenerate |
| Energy grid convergence | ~5% change N=40→48 | not converged until Step 2 passes |
| Old CHSH | S = 1.92 / 2.32 — **not re-examined** | quote only after Step 4 |
| Electron energy (Henke et al.) | **80 keV** (not 200) | citation correction |
| Test suite | 9 tests, ~15 min/run CPU, SHA-256 manifest | keep green |

---

## 4. Asset map

**Workspace (this sandbox):**
- `/home/user/DIRM-3D/` — full Drive mirror, 330 files, 529 MB, 8 subfolders (root 68 · Celestial 25 · Bell 23 · Press 10 · TEM 7 · Duplicate 13 · Colab 48 · Physics_Core 103 · Path 1 = 33)
- `/home/user/uploads/` — **audit package (NOT in git, by user's choice):** positivity-audit PDF, infographic PNG+PDF, `dirm3d_tem_entanglement_suite.py` (66 KB), `run_phase6_production.py`, `populate_latex_from_results.py`, `update_dirm3d_submission_package.py`, `SHA256SUMS.txt`
- `/home/user/DIRM-3D-NEXT-SESSION-BRIEF.md` — this file
- `/home/user/google_drive/` — connector download staging (empty)

**GitHub:** `git@github.com:FrantisekNemergut/DIRM-3D.git` — `main` @ `44d1a7f`, tracks `origin/main`. SSH key `arena-dirm3d-backup-2` (private key at `~/.ssh/id_ed25519`; GitHub fingerprint approval was completed12 Dec). Push works: `git push`.

**Google Drive (source IDs):**
- DIRM-3D folder: `1ZCGqN2ewoNNuIy5_7x8RcArKDZCi4rIB`
- Audit report (corrected): `1ZLpJUVh57TVRoNl5h3dNeXkI361YpHz8dSKZkY9vhH8`
- History paper (corrected): `1LgdzXMFNlMf3FBvL8NzD1TMXuiNMQm-KUJaItX2Kiic`
- Physics_Core: `1VBW8NSpnmWGuaMoKIp81U2sRGClEJX-m` (103)
- Colab Notebooks: `1qvSYG3Nr0tZ9a81TpcocOdhoE-crYlal` (48)
- Path 1 archive: `1LH7iq42XwclWrtPh5BSRMnChkWhQ6hOa` (33)
- Bell Test Era: `1A9q2lbRZmJ9cV-Y7FPfHkLWVFV6T1TKv` (23) — prior CHSH art for Step 4
- Celestial: `1hgknrf5_e7x6MFGU9DrbNl7LNJjxsZSY` (25) · Press: `1XRV_9EutXBzJ9dMGgi8N7mKzZIpWHcBW` (10) · TEM: `1xNE3amC4x3ESTKJU4kzeuPoJvb7Nr2S8` (7) · Duplicate: `14H68RKupsD2694erB5cW7OOxKkc8RE_c` (13)

---

## 5. Already done — do not redo
1. Tasks 1–4 of the December session: Drive audit/index, DIRM-3D folder consolidation (89+44 files), opaque-doc renaming, category folders, full local mirror (330 files verified vs Drive).
2. Both Drive documents corrected for the withdrawn entanglement claim (banner + markers + 12-point notice).
3. SSH key incident: history rewritten, key revoked/replaced, force-push verified.
4. Local git repo initialized, committed, packed (490 MB), pushed.

## 6. Open decisions for the new conversation
1. **GPU venue for Step 2** — Colab? local CUDA machine? (suite already try-imports CuPy; `run_phase6_production.py` is venue-agnostic)
2. **Commit `uploads/` to git?** — currently excluded by explicit user choice; recommended *yes* before heavy edits so the audit scripts are versioned.
3. **Withdrawn tables in the LaTeX package** — pull `sec_utem_entanglement_v4.tex` numbers now, or regenerate in place after Step 2?
4. **Where new results live** — suggest `results/` in the repo + a new Drive subfolder `DIRM-3D_v5_Results`.
5. **Step 4 basis choice** — existing spin basis as control first (recommended), OAM basis as the headline test after Step 1.

## 7. Kickoff checklist for the new conversation
```bash
# 1. environment sanity
python3 uploads/dirm3d_tem_entanglement_suite.py verify --quick   # 9 tests must pass
python3 -c "import cupy" || echo "CPU fallback only — decide GPU venue first"
# 2. read the audit for full context
uploads/Nemergut_2026_DIRM3D_Positivity_Audit_No_Hopfion_Photon_Entanglement.pdf
# 3. then start Step 1 (OAM qubit) per Section 2
```

— End of brief —
