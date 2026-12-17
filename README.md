# Ebola GNN Forecasting (v10)

One-step and multi-step forecasting of Ebola cases by health zone in the DRC (August 2018 to January 2020), comparing graph neural networks with statistical and machine learning baselines under graph ablations.

## Key findings

- **Fixed test window:** ST-GCN has the lowest RMSE (1.536, against 1.768 for persistence). Persistence has the lowest MAE (0.607).
- **Graph structure:** there is no evidence that health-zone adjacency helps the GAT. The real graph (RMSE 1.588) does not beat no edges (1.560) or shuffled graphs (mean 1.576).
- **Rolling origin:** GAT has the lowest RMSE (3.376), but GAT without edges (3.391) and with shuffled edges (3.398) are very close.
- **Four-step walk-forward:** no model beats persistence on mean zone RMSE.
- **Leave one zone out:** XGBoost beats persistence in 6 of 29 zones.

## Data

| Item | Description |
|---|---|
| Source | `dataonly_ebolaDRC.csv`, Andersen lab compilation of WHO situation reports |
| Panel | 29 health zones × 76 reporting periods (mostly 7 days) |
| Target | Confirmed + probable increments in the next period |
| Cases | 3,521 with negative corrections set to 0 (3,375 net) |
| Sparsity | 73.7% of zone-period cells are zero |
| Graph | HDX health-zone adjacency: 52 edges, 5 isolated zones |

## Evaluation protocol

| Split | Target weeks | Count |
|---|---|---|
| Train | 2018-08-20 to 2019-06-23 | 45 |
| Validation | 2019-06-30 to 2019-09-01 | 10 |
| Test | 2019-09-08 to 2020-01-26 | 20 |

- Features use only past observations (lags, rolling statistics, growth, degree and betweenness centrality).
- Scaling and zone shares come from training data. Hyperparameters and early stopping use validation data.
- All models are scored on the same 580 test (zone, week) pairs.
- Uncertainty of paired differences is estimated with a week-block bootstrap.

## Models

- **Baselines:** persistence, national share, national autoregression (two share variants), simple exponential smoothing, moving average, ARIMA(2,1,1)
- **Learned:** pooled ridge, XGBoost, LSTM
- **Graph:** GCN, GAT, ST-GCN (5-seed ensembles)

## Setup

The reported run used Python 3.13 and PyTorch 2.11.0, on CPU.

```bash
pip install numpy pandas scipy scikit-learn networkx matplotlib \
            torch torch_geometric xgboost statsmodels shap geopandas
```

`geopandas` is needed only to rebuild the adjacency file.

## How to run

1. Place `dataonly_ebolaDRC.csv` in the notebook folder.
2. If `zone_adjacency.csv` does not exist, download the health-zone shapefile from [HDX](https://data.humdata.org/dataset/drc-health-data) and set `SHP_PATH`.
3. Run all cells of `Ebola_xai_v10.ipynb` in order.

The two preparation cells are skipped when their output files already exist. Delete those files to rebuild them. In the rolling-origin section, set `ROLL_NOEDGE` and `ROLL_SHUFFLED` to `False` to shorten the run.

## Notebook sections

| Section | Content |
|---|---|
| 0–2 | Data preparation, graph, zone × week panel |
| 3 | Linear test of spatial predictive information |
| 4–5 | Baselines, GNNs and tuning |
| 6 | Test results, paired comparisons, national and count-based controls |
| 7 | Graph ablation |
| 8 | Recursive walk-forward and rolling-origin evaluation |
| 9 | Split-conformal prediction intervals |
| 10 | SHAP and GNNExplainer |
| 11–12 | Leave-one-zone-out and negative-count sensitivity |
| 13–14 | Summary tables and figures |

## Outputs

- **Data:** `ebola_drc_who_panel.csv`, `zone_adjacency.csv`
- **Results:** `results_test_pairs.csv`, `paired_comparisons.csv`, `predictions_long.csv`, `tuning_summary.csv`, `ablation_graph.csv`, `ablation_tests.csv`, and further per-section CSV files
- **Figures:** `fig1_data.png`, `fig2_models.png`, `fig3_graph.png`, `fig4_rolling.png`

## Limitations

- Counts are dated by report, not by symptom onset.
- Adjacency is not a measure of human mobility.
- Results come from a single epidemic, and the test window is its low-incidence tail.
- Hyperparameters chosen on the 2019-06-30 to 2019-09-01 validation window are reused at earlier rolling and walk-forward origins, so those evaluations are not strictly prospective.
- The paired comparisons are not corrected for multiple testing.
- Conformal intervals are wide, and coverage is observed rather than guaranteed.
- SHAP and GNNExplainer describe model behaviour, not disease transmission.

## Author

Moses, PhD candidate in Artificial Intelligence, Université de l'Assomption au Congo (UAC), Butembo.
