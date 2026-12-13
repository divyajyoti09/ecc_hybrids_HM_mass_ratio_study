# Eccentric NR Hybrid Match Analysis

Tools for measuring how well quasi-circular and eccentric waveform models reproduce **eccentric numerical-relativity (NR) hybrid waveforms**. Matches are computed between each hybrid (the (2,2) mode) and:

- **IMRPhenomXP**, a quasi-circular model, used as a baseline.
- **TEOBResumS-Dali**, an eccentric effective-one-body model, with its eccentricity, mean anomaly and starting frequency optimised to minimise the mismatch.

Everything is reported as the **mismatch** `1 - match`, maximised over time and phase, using the aLIGO zero-detuned high-power PSD with a 20 Hz low-frequency cutoff.

---

## Repository contents

| File | Role |
|---|---|
| `Match.ipynb` | Main notebook: computes the Phenom mismatches, makes the plots, and shows waveform overlays |
| `hybrid_match.py` | Core library: loads a hybrid, generates a model waveform, returns the mismatch |
| `simulation_data.py` | The list of simulations `(code, q, e0, l0)` |
| `optimize_match.py` | Multi-start optimiser for the Dali parameters (and Phenom `f_ref`) |
| `run_optimization.py` | Batch driver that loops the optimiser over all simulations and saves a CSV |

The notebook imports only `hybrid_match` and `simulation_data`. `optimize_match.py` and `run_optimization.py` are run separately and produce the CSV files the notebook reads for the Dali results.

---

## The Python modules

### `hybrid_match.py`

The core library. The main entry point is `get_match(...)`:

```python
from hybrid_match import get_match, PHENOM, DALI

mismatch, idx, phase = get_match(code="0069", M=70.0, iota=0.5, DL=1000.0,
                                 approximant=PHENOM)
mismatch, idx, phase = get_match(code="0069", M=70.0, iota=0.5, DL=1000.0,
                                 approximant=DALI, ecc=0.1, anomaly=0.0, fref=20.0)
```

What it does:

- **Loads the hybrid.** It reads `{code}_Ebersold_EccTD_22_hyb_final.h5` from the `new_hybrids` folder. It takes the (2,2) mode, rescales it to physical units for the chosen total mass `M` (solar masses) and distance `DL` (Mpc), projects it onto `h+` at inclination `iota`, and resamples it to 4096 Hz. Time is set so that **t = 0 is the peak of |h|** (merger).
- **Generates the model waveform** through PyCBC's `get_td_waveform`:
  - `PHENOM` (`"IMRPhenomXP"`) is non-spinning and (2,2)-only.
  - `DALI` (`"teobresums"`) is registered with PyCBC as a custom waveform from the `teobresums` package. It takes `ecc` (eccentricity) and `anomaly` (mean anomaly).
- **Mass ratio.** `q` is read from the SXS metadata (`SXS:BBH:{code}v2.0`) unless you pass it explicitly.
- **Starting frequency.** By default `f_ref` is derived from `xref = 0.0337` via `x = (Mω)^(2/3)`. You can override it with `fref=<Hz>`, which is how the optimiser sets it.
- **Computes the mismatch.** The model is interpolated onto the hybrid's time grid, and PyCBC's `match` is evaluated, maximised over time and phase. It returns `(1 - match, idx, phase)`.
- **Optional waveforms.** With `return_waveforms=True` it also returns `(hp_hybrid, hp_model)`, which the notebook uses for the overlay plot.
- **Helper.** `M_by_R(M, DL)` returns the dimensionless M/R factor, used to normalise strain in plots.

> The data path `BASE` at the top of the file is hard-coded. Edit it to point at your own `new_hybrids` folder.

### `simulation_data.py`

A plain list called `simulations`, with one tuple per NR simulation:

```python
simulations = [
    (code, q, e0, l0),   # SXS code (str), mass ratio, initial eccentricity, initial mean anomaly
    ...
]
```

The notebook and the optimiser read it to know which simulations to process. The `e0` value is also used to colour the scatter plots and to set the upper bound on the Dali eccentricity search.

### `optimize_match.py`

Finds the model parameters that minimise the mismatch for a single simulation. The main function is `optimize_match(code, mass, mass_ratio, iota, distance, simulations, approximant=DALI, ...)`.

The algorithm:

1. Draw `n_trials` random candidates within the parameter bounds.
2. Evaluate their mismatches in parallel (joblib).
3. Take the best `n_starts` candidates.
4. Run independent **Nelder-Mead** optimisations from each one, in parallel.
5. Return the best result as `((ecc, anomaly, fref), minimum_mismatch)`.

What is optimised depends on the approximant:

| Approximant | Free parameters | Bounds |
|---|---|---|
| `DALI` | eccentricity, mean anomaly, `f_ref` | ecc in [0.03, e0 + 0.2], anomaly in [-π, π], `f_ref` in [12, 25] Hz |
| `PHENOM` | `f_ref` only (the model is quasi-circular) | `f_ref` in [12, 25] Hz |

For `PHENOM`, the returned eccentricity and anomaly are `0.0`.

### `run_optimization.py`

Batch driver. It loops over every simulation in `simulation_data.py`, calls `optimize_match` for **Dali only**, and appends one row per simulation to a CSV:

```
code, q, e0_initial, l0_initial, e0_opt, l0_opt, f0_opt, minimum_mismatch
```

Features:

- Shows a coloured tqdm progress bar with elapsed time and ETA. The bar turns yellow if any simulation fails.
- Is **resumable**: simulations already in the CSV are skipped, and each result is flushed to disk immediately.
- Logs failures to `optimization_errors.txt`.
- Uses a fixed total mass `MASS` (set at the top of the file). Run it once per mass, changing `MASS` and `OUTPUT_FILE`, to produce the four files the notebook expects.

Run it in the background with:

```bash
nohup bash -c 'python -u run_optimization.py; echo "Exit status: $?"' > run_optimization.log 2>&1 </dev/null &
```

---

## The notebook: `Match.ipynb`

| Section | What it does |
|---|---|
| Setup | Imports, plot styling, and the base data path `BASE` |
| 1. Compute IMRPhenomXP mismatches | For each simulation, computes the Phenom mismatch on a total-mass grid of 5 to 200 Msun (step 5), in parallel with `ProcessPoolExecutor`. Writes one `.txt` per simulation to `Data/phenom_match/`. |
| 2. Plotting helpers | `load_points` and `plot_mismatch_vs_q` build a 2x2 scatter of mismatch against mass ratio at M = 50, 100, 150 and 200 Msun, coloured by eccentricity, with horizontal threshold lines at 0.035 and 0.01. |
| 3. Hybrid vs IMRPhenomXP | Loads the Phenom results and makes the scatter plot. |
| 4. Hybrid vs TEOBResumS-Dali | Reads `optimized_parameters_M{50,100,150,200}.csv` from `optimization_results/` and makes the same scatter plot using each row's `minimum_mismatch`. |
| Waveform overlay | For one simulation (`CODE`, default `"1364"`), regenerates the hybrid and the optimised Dali waveform at each of the four masses and plots them on top of each other: hybrid solid orange, Dali dotted black, with `r h+/M` against `t/M`. |

Fixed settings used throughout: inclination `iota = 0` and distance `DL = 1` Mpc. These must match the values used when generating the data.

---

## Typical workflow

1. Put the hybrid `.h5` files in your `new_hybrids` folder, and set `BASE` in `hybrid_match.py` and in the notebook.
2. Make sure `simulation_data.py` lists your simulations.
3. Run `run_optimization.py` for each total mass (50, 100, 150, 200) to create the optimised-parameter CSVs.
4. Open `Match.ipynb` and run the cells in order: the Phenom computation, the plots, then the Dali plot and the waveform overlay.

## Requirements

- Python 3 on Linux. The notebook's parallel run relies on process forking.
- [PyCBC](https://pycbc.org/) and `lalsuite`
- [`sxs`](https://github.com/sxs-collaboration/sxs) (mass-ratio metadata)
- [`teobresums`](https://bitbucket.org/eob_ihes/teobresums/) Python wrapper
- `numpy`, `scipy`, `pandas`, `h5py`, `matplotlib`, `joblib`, `tqdm`
- A LaTeX-style serif font (`cmr10`) for the plot styling, which ships with matplotlib

## Notes

- The mismatch is maximised over time and phase but **not** over sky position or polarisation. The model is compared with the hybrid's `h+` only.
- Plots in the notebook use `coalign_waveforms` (flat PSD) for visual alignment. The quoted mismatch always comes from `get_match` (aLIGO PSD), so the overlay can look slightly different from the number in the panel title.
