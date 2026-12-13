# LANL edge validity audits

Code for a measurement study of lateral-movement detection on the LANL authentication data.

We re-implement the LANL components of KnowGraph (Zhou et al., CCS 2024): an Euler-style main model, the authentication model, EncG, and a per-edge Markov logic network solved exactly. KnowGraph has no public code, so this is our own implementation, not the authors'. The audits test how the red-team labels, edge definitions and rule weights affect the evaluation. Their protocols are in `protocols/`; the one exploratory script is marked as such below.

**Main finding.** 504 of the 525 malicious test edges come from one source host, C17693. At 0.5% FPR, no learned detector finds more than two of the other 21 edges. A strong pooled LANL score is therefore not evidence of coverage across hosts.

## Repository layout

```
src/        preprocessing, models, MLN and the main analysis
audits/     audit and reporting scripts
protocols/  audit protocols
run_all.sh  the full pipeline, from raw logs to final numbers
```

| Script | What it does |
|---|---|
| `src/prep_lanl.py` | daily 30-minute edge files and `nodes.npy` in `data/prep/`, all authentication types |
| `src/make_pairs.py` | rule-fitting pairs and the shared test sample (all 525 malicious, 2 M benign edges) |
| `src/main_model.py`, `src/auth_model.py`, `src/encg.py` | neural predicates; one model per seed, saved as a `.pt` checkpoint and `.npz` scores |
| `src/variants.py` | MLN with rule weights fixed by domain knowledge |
| `src/analysis.py` | detection metrics, per-host results and ROC curves |
| `audits/prep_audit.py` | label audit and the twelve edge constructions |
| `audits/round1.py`, `audits/round2.py` | workload, rule ablations, FPR budgets, new-edge baseline, bootstrap |
| `audits/prospective.py`, `audits/encg_burst.py` | prospective scoring and the EncG burst intervention |
| `audits/round3.py`, `audits/round3_explore.py` | supervision with real attack labels and the cluster bootstrap; exploratory follow-up (not pre-specified) |
| `audits/round3_proxies.py` | alternative proxy labels for the rule weights |
| `src/prep_ntlm.py`, `audits/fidelity.py` | NTLM-only graph and the fidelity checks |
| `audits/lanl_report.py` | the recommended reporting checks for any detector's edge scores |

## Setup

Python 3.10 with PyTorch 2.4 (CUDA 12.1), PyTorch Geometric 2.6, NumPy, SciPy, pandas and scikit-learn:

```bash
pip install "torch==2.4.*" --index-url https://download.pytorch.org/whl/cu121
pip install "torch_geometric==2.6.*" numpy scipy pandas scikit-learn
```

`audits/prep_audit.py` also needs `pigz`. We used one RTX 3090 (24 GB), 80 CPU cores and 314 GB of RAM.

The experiments use the public LANL authentication log and red-team file (CC0). Put `auth.txt.gz` and `redteam.txt.gz` in `data/`; [DATASET.md](DATASET.md) explains where to get them and how they are processed.

## Reproducing the results

```bash
bash run_all.sh
```

This takes about two days on the hardware above. It trains the main, authentication and EncG models for five seeds, runs all audits, and ends by checking the recomputed counts against the paper: 749 red-team events, 525 malicious and 79,904,287 benign test edges, 504 malicious edges from C17693, and 255,624 rule-fitting pairs. Each step can also be run on its own with its command from `run_all.sh`, once its inputs exist.

Outputs go to `results/`:

| File | Contents |
|---|---|
| `analysis.json`, `roc_points.npz` | main detection results, per-host hits and low-FPR ROC curves |
| `prep_audit/prep_audit.json` | label audit and the twelve edge constructions |
| `round1.json`, `round2.json` | workload, rule ablations, FPR budgets, novelty baselines and bootstrap |
| `prospective/`, `encg_burst.json` | prospective scoring and the EncG burst intervention |
| `round3.json`, `round3_explore.json`, `round3_proxies.json` | supervision with real labels, cluster bootstrap, proxy labels |
| `fidelity_caps.json`, `fidelity_ntlm.json` | the two fidelity checks (models in `caps/` and `ntlm/`) |
| `logs/` | logs of the model runs, rule variants and main analysis |

## Checking your own detector

Save your scores as `scores.npy`: one score per row of `results/pairs.npz` with `split == 1`, in file order, higher meaning more anomalous. Then run

```bash
python audits/lanl_report.py . scores.npy
```

It prints per-host detections at a strict 0.5% FPR threshold, results with and without C17693, AP at the true prevalence, expected benign alerts per day, and the two no-learning baselines for comparison. It reads `results/pairs.npz`, `results/analysis.json` and `data/prep/nodes.npy`, so run `run_all.sh` first.

## License

MIT, see [LICENSE](LICENSE). Questions and bug reports are welcome as GitHub issues.
