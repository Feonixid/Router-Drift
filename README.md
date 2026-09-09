# Router-Drift

Code and results for *Explicit Routing Supervision Does Not Prevent Catastrophic Forgetting in Mixture-of-Experts Models*.

## What this is

A study of whether explicitly supervising a Mixture-of-Experts router to specialize by domain protects it from catastrophic forgetting during continual learning. It does not, for two independent reasons diagnosed in the paper, and a partial fix is proposed and tested against standard baselines.

The paper is `router_drift_paper.pdf` (source: `router_drift_paper.tex`).

## Reproducing the paper

`reproduce_paper.py` is the single canonical script. It reproduces every number in Table 1 and Table 2 and generates all three figures used in the paper. Requires two GPUs (written for Kaggle's T4 x2). Runtime is roughly 25 to 35 minutes.

Paste the entire script into one Kaggle notebook cell with the accelerator set to GPU T4 x2 and run it. It will print every table's numbers to the console and save three files to `/kaggle/working/`:

- `fig_lockstep_drift.png` (Figure 1)
- `fig_ewc_transition.png` (Figure 2)
- `fig_final_comparison.png` (Figure 3)

These three PNGs are already included in this repo, generated from the run whose full console output is transcribed in `results_raw.csv`.

## Raw results

`results_raw.csv` is a direct transcription of that run's console output: every phase-boundary and calibration-epoch accuracy value, by condition and seed, exactly as printed. Nothing in it is computed or estimated beyond what the script itself reported; it was cross-checked against Table 1 and Table 2 in the paper and matches to within rounding. This is the file the paper's Code and Data Availability section refers to when it says raw per-seed results are available.

## On the two EWC figures

`round10_ewc_transition.png` is kept deliberately, not as leftover clutter. It is from an earlier, independent run of the exact same EWC bisection (same seeds, same code, same four lambda values) that produced a sharp, non-monotonic cliff, in contrast to the flat result in `fig_ewc_transition.png` from the canonical run. The paper's Section 4.5 reports both outcomes explicitly: the bisection itself does not reproduce run to run, which is treated as evidence for the paper's central claim about EWC rather than noise to discard. This image is the primary source for that comparison.

`forgetting_curve.png` and `forgetting_ablation.png` (plus its duplicate) are earlier exploratory figures from the first two rounds of this project, predating the fixes to a threading-related RNG bug described in the paper's Section 3.3 and Appendix A. They are not cited in the current paper text, and the scripts that generated them are not yet in this repo either. They are being kept for now but are candidates for removal, or for restoring alongside the round-by-round scripts, once that decision is made (see Status below).

`round10_final_comparison.png` shows an older, superseded version of Table 2's numbers (calibrate at 0.617 rather than the current 0.597) from before the canonical run. Unlike `round10_ewc_transition.png`, nothing in the paper text discusses two different final comparisons, so this file does not have the same justification for being kept. It is a leftover, not evidence of anything the paper claims, and should probably be removed.

## Repository contents

| File | What it is |
|---|---|
| `router_drift_paper.pdf` / `.tex` | The paper |
| `reproduce_paper.py` | Canonical reproduction script (see above) |
| `fig_lockstep_drift.png` | Figure 1: continuous routing-drift trace |
| `fig_ewc_transition.png` | Figure 2: EWC bisection, canonical run (flat result) |
| `fig_final_comparison.png` | Figure 3: final three-way comparison |
| `round10_ewc_transition.png` | EWC bisection, earlier run (cliff result) — referenced in Section 4.5, not embedded in the PDF |
| `results_raw.csv` | Per-seed, per-phase raw accuracy values behind Tables 1 and 2 |
| `round10_final_comparison.png` | Superseded, candidate for removal (see above) |
| `forgetting_curve.png`, `forgetting_ablation.png`, `forgetting_ablation (1).png` | Early exploratory figures, not cited in the current paper, candidates for removal (see above) |
| `LICENSE` | MIT |

## Status / what is not yet in this repo

The individual round-by-round scripts that trace how the diagnosis was reached (RNG bug, gate-detachment attempt, deterministic-attention attempt, the six-condition and eight-condition studies, etc.) are not yet included here. `reproduce_paper.py` supersedes all of them for reproducing the paper's numbers, but the paper's Code and Data Availability section currently describes the repository as containing "training loops for all experimental rounds." Either those scripts should be added, or that sentence should be edited to describe only the consolidated script.

Raw per-seed results are now included as `results_raw.csv` (see above), which closes the gap that used to exist here.

## Citation

If you use this code or the paper, please cite:

Shabani, L. (2026). Explicit Routing Supervision Does Not Prevent Catastrophic Forgetting in Mixture-of-Experts Models.
