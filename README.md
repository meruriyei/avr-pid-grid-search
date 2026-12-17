# AVR–PID benchmark: grid-search audit of published metaheuristic tunings

Scripts and data for the manuscript *The AVR–PID benchmark is under-specified: a grid-search audit of published
metaheuristic tunings* (Junyu Ma, Shanghai University of Engineering Science).

The repository contains every script used for the tables, figures and checks in the paper, their outputs, the gain
sets and printed values taken from the sources, and the census of 2021–2026. The manuscript itself and the source
papers are not included. Comments and some console output are in Chinese; file names and this guide are in English.

## Requirements

Python 3.10+ with `numpy` (2.0 or later) and `matplotlib`. The checks in `analysis/independent_check/` also need
`scipy` and `control`, or MATLAB/Octave for the `.m` files.

Run scripts from the repository root, e.g. `python analysis/tables_main.py`. The exceptions are `census/query.py`,
`query_2004_2020.py`, `title_screening.py`, `fulltext_screening.py` and `check_extraction.py`, which run from `census/`.

## Where each result comes from

| Item | Script | Output |
|---|---|---|
| Closed-loop step response (partial fractions), used by all scripts | `avr_model.py` | `avr_model_output.txt` |
| ITSE minimiser and ratios versus horizon | `analysis/plot_horizon.py`, `checks_02.py` | `itse_vs_horizon.json`, `checks_02.json` |
| Ratio figure, cost-landscape figure | `analysis/plot_ratio.py`, `plot_landscape.py` | `analysis/figures/` |
| Main table of the twelve ITSE sets | `analysis/tables_main.py` | `tab_main.tex`, `main_table.json` |
| Reproduction of printed metrics; minimisers by horizon | `analysis/tables.py` | `tab_repro.tex`, `tab_opt.tex` |
| Derivative filter, parallel form | `analysis/checks_04.py`, `tables_filter.py` | `filter_scan.json`, `tab_filter.tex` |
| Alternative readings of the undefined integrand | `analysis/checks_05.py`, `checks_07.py` | `ug_*.json` |
| Delayed step; derivative on the measurement (PI-D) and controls | `analysis/checks_08.py`, `checks_10.py` to `checks_12.py` | `delayed_step.json`, `pid_structure*.json` |
| Re-run PSO, DE and ABC | `analysis/rerun_optimisers.py`, `tables_rerun.py` | `rerun.json`, `tab_rerun.tex` |
| The same with a population of 300 and 50 iterations | `analysis/rerun_swapped.py` | `rerun_swapped.json` |
| Evaluations to target, ERT (Table 4 and the same on instances A, B and C) | `analysis/checks_19.py` | `checks_19.json`, `tab_conv.tex`, `tab_conv_inst.tex` |
| Pairs that change order between settings; census counts by tolerance, band and correction; sensor-output reading | `analysis/checks_18.py` | `checks_18.json`, `tab_census_sens.tex` |
| Other cross-checks (RK4, coarse time grids, standard-form filter, local search) | remaining `analysis/checks_*.py` | `checks_*.json`, logs |
| Independent check with a transfer-function toolbox and Runge–Kutta integration | `analysis/independent_check/` | `octave_output.txt` |
| Checks of single sources | `check_*.py` | `check_*_output.txt`, `analysis/data/*_W.json`, `ika_J.json` |

Outputs without a folder are in `analysis/data/`.

## Census of 2021–2026 (`census/`)

| Step | File |
|---|---|
| Protocol | `protocol.md` (English), `protocol_original_zh.md` (original; later entries only added to its list of departures; it uses the original file names) |
| OpenAlex query of 6 December 2026, 559 works | `query.py`, `query_result.json` |
| Title rules, 43 works | `title_screening.py`, `candidates.json` |
| Full-text rules, 25 retained | `fulltext_screening.py`, `fulltext_screening.json`, `fulltext_screening_manual.json` |
| The seven decisions made by hand, in English | `manual_decisions.md` |
| Transcribed gains, metrics and settings | `extraction/` |
| Recomputation and alternative readings | `readings_test.py`, `analysis_*.py` (ITAE comparisons: `analysis_itae.py`, `analysis_itae_sensor.py`, `analysis_itae_added.py`) |
| Census tables | `tables.py` |
| Same frame and title rules for 2004–2020 | `query_2004_2020.py`, `query_result_2004-2020.json`, `coverage_2004-2020.json` |

The transcriptions in `extraction/` were made with generative AI tools and checked as described in Section 3.6 of the
paper. Re-running a query returns the current state of OpenAlex, which may differ from the stored result.
