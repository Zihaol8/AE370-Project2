# AE 370 Project 2

This package reproduces the report *Gust-driven torsion of a tapered cantilever wing*.

## Run the studies

Use Python 3.11 or newer with the pinned dependencies below. The calculations were verified with Python 3.12 and the versions in `requirements.txt`.

From the root of the Overleaf source bundle or the extracted code bundle, run

```sh
python -m pip install -r code/requirements.txt
python code/reproduce.py
```

On macOS and Linux, use `python3` if `python` is unavailable. The run performs the manufactured-solution and sine-mode tests, the static check, the grid and time-step study, the full gust sweep, and the damping and feedback sensitivity analysis. The script generates all outputs without internet access after dependency installation.

| File | Contents |
| --- | --- |
| `solver.py` | Grid assembly, tridiagonal operations, outputs, and trapezoidal time marcher |
| `wing.py` | Dimensional properties, feedback stiffness, and gust input |
| `verification.py` | Manufactured solution, exact discrete mode, and static torque check |
| `gust_study.py` | Sweeps, peak metrics, refined references, and post-gust energy bounds |
| `reproduce.py` | Simulation driver, CSV export, figure generation, and LaTeX tables |

The script writes the CSVs below in `data/`, four figure PDFs in `figures/`, and the table rows and values in `generated.tex`.

| Data file | Contents |
| --- | --- |
| `space_convergence.csv` | Manufactured-solution relative errors |
| `time_convergence.csv` | Discrete eigenmode errors and energy drift |
| `static_check.csv` | Independent steady solution with aerodynamic feedback off |
| `peak_resolution.csv` | Individual production/refinement differences for the 15 verification scenarios |
| `gust_peaks.csv` | Absolute peaks, times of peaks, static references, modal projections and tail bounds |
| `sensitivity.csv` | Peak envelopes with different damping and aerodynamic feedback |
| `short_gust_history.csv` | Time history for the 30 ms gust and the strongest taper |

For the PDF attachments, extract the seven files into a `code/` subdirectory with the basenames listed above, then run the same commands from its parent. If working from the Overleaf project, use `main.tex` with pdfLaTeX. The precomputed numerical figures and table data are already included in that project. 
