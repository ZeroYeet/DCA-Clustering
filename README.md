# DCA Clustering

This project clusters tabular bank-customer data with an implementation of
IP-DCA (inertial proximal difference-of-convex algorithm). It includes a
preprocessing pipeline and a command-line script for evaluating CSV datasets.
The clustering approach is based on the minimum sum-of-squares clustering
(MSSC) formulation and DC programming/DCA methods described in the references
below.

## Datasets

Place CSV files in `data\`. The repository includes:

| File | Source |
| --- | --- |
| `bankCustomers.csv` | [BankCustomers dataset](https://gist.github.com/jrgamez/c9ea9e8a5d6d000619b31b8499af6a83#file-bankcustomers-csv) |
| `bankVN80k.csv` | [Vietnam Bank Churn Dataset 2025](https://www.kaggle.com/datasets/tranhuunhan/vietnam-bank-churn-dataset-2025) |
| `CC.csv` | [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) |


## Requirements

Use Python 3.10 or later. Install the packages used by the evaluator:

```powershell
python -m pip install numpy scikit-learn matplotlib tabulate
```

## Run an evaluation

From the project directory, evaluate all CSV files in `data\`:

```powershell
python evaluate_dca.py
```

Evaluate one dataset by its filename without the `.csv` extension:

```powershell
python evaluate_dca.py --dataset bankVN80K
```

To choose a target column by its header name or zero-based index:

```powershell
python evaluate_dca.py --dataset churn --target-column cluster_group
python evaluate_dca.py --dataset churn --target-column 24
```

To treat a dataset as unlabeled:

```powershell
python evaluate_dca.py --dataset churn --no-target
```

Compare DCA and K-means on the same local dataset:

```powershell
python compare_dca_kmeans.py --dataset bankVN80k
```

By default, the script evaluates all CSV files in `data\`, infers the cluster
count from the target column, and writes the comparison to
`results\dca_kmeans_comparison.csv`. To run one unlabeled dataset, provide the
cluster count explicitly:

```powershell
python compare_dca_kmeans.py --dataset churn --no-target --n-clusters 3
```

## Estimate the number of clusters with the elbow method

Run the separate elbow script on one dataset:

```powershell
python elbow_dca.py --dataset bankVN80k_2 --target-column cluster_group
```

By default, it tests `K=2` through `K=10` on one reproducible sample of up to
5,000 rows, with 3 DCA initializations per K. It saves the MSSC values to
`results\<dataset>_elbow.csv` and an elbow chart to
`results\<dataset>_elbow.png`.

Override the search range, sample size, or initializations as needed:

```powershell
python elbow_dca.py --dataset bankVN80k_2 --target-column cluster_group --min-k 2 --max-k 8 --sample-size 10000 --n-init 5
```
For unlabeled data, add `--no-target` to use every column as a feature.

Useful options:

| Option | Description |
| --- | --- |
| `--dataset NAME` | Evaluate one dataset or `all` (the default). |
| `--target-column NAME_OR_INDEX` | Select the target column; defaults to the last column. |
| `--no-target` | Do not use a target column. Requires `--n-clusters`. |
| `--n-clusters N` | Set the number of clusters explicitly. |
| `--no-header` | Treat the CSV as having no header row. |
| `--t VALUE` | Set the DCA penalty parameter (default: `10`). |
| `--n-init N` | Number of initializations (default: `10`). |
| `--max-iter N` | Maximum iterations per initialization (default: `1000`). |
| `--tol VALUE` | Convergence tolerance (default: `1e-6`). |
| `--random-state N` | Set the random seed (default: `42`). |
| `--no-vns` | Disable VNS refinement of each initialization. |
| `--output PATH` | CSV results path; defaults to `results\<dataset>_dca_results.csv` for one dataset, or `results\dca_results.csv` for all datasets. |
| `--plot PATH` | Chart path; defaults to `results\<dataset>_dca_results.png` for one dataset, or `results\dca_results.png` for all datasets. |

## Evaluation metrics and outputs

The evaluator prints a summary, writes a CSV file, and saves a bar chart.
Results include the number of samples, features, and predicted clusters,
runtime, iterations, and these metrics:

| Metric | Meaning | Better |
| --- | --- | --- |
| Soft MSSC | DCA objective `F(U, V)` evaluated with the possibly fractional membership matrix. | Lower |
| Hard MSSC | Sum of squared distances for the returned hard labels, with centers recomputed as cluster means. | Lower |
| Penalty | Raw exact-penalty value `p(U) = sum(u * (1 - u))`; zero means memberships are integral. | Lower |
| Normalized penalty | Raw penalty divided by its maximum over column-simplex memberships; ranges from 0 (hard) to 1 (maximally diffuse). | Lower |
| Silhouette | Cohesion and separation of the predicted clusters. | Higher |
| Davies-Bouldin Index | Average similarity between each cluster and its most similar other cluster. | Lower |
| Adjusted Rand Index (ARI) | Agreement between predicted clusters and the provided target labels, adjusted for chance. | Higher |

The result key and elbow CSV column `mssc` remain aliases for `soft_mssc` for
compatibility.
`hard_mssc` is computed from `argmax(U)` labels and their recomputed centroids;
it can therefore differ from the soft objective. The penalized objective is
still `soft_mssc + t * penalty`. The elbow CSV retains its `mssc` column and
adds explicit `soft_mssc`, `hard_mssc`, and penalty diagnostics; the existing
elbow estimate continues to use `mssc`.

IP-DCA starts `rho` at its theoretical bound, then attempts up to 20 geometric
reductions by a factor of 0.9, accepting only non-increasing penalized
objectives. If a later step with the reduced value increases the objective, it
retries that step with the theoretical bound. The reported `rho` and
`rho_reduction_steps` make this adjustment visible. Squared distances are
computed in bounded-size chunks to avoid allocating a full
clusters-by-samples-by-features temporary array.

By default, each initialization is refined with bounded VNS: up to 10
Hamming-neighborhood shakes (neighborhood sizes 1–5), each followed by two
Lloyd steps, retaining only hard-MSSC improvements. Use `--no-vns` to compare
against the original initialization strategy.

Silhouette is reported on its standard `[-1, 1]` scale. ARI is also reported
on its standard scale and is only available when a target column is included.
The Davies-Bouldin Index is computed using all samples and is lower for more
compact, better-separated clusters. It is left blank when the clustering has
fewer than two clusters or assigns every sample to its own cluster.
Silhouette is calculated on up to 2,000 randomly selected samples when the
dataset is larger; the subset is reproducible for a given `--random-state` and
includes at least one sample from every predicted cluster when there are at
most 2,000 clusters. If there are more clusters than the metric sample limit,
Silhouette is left blank rather than calculated on a subset that omits
clusters. Silhouette is also left blank when the evaluated subset has fewer
than two clusters or assigns every sample to its own cluster. The reported
cluster count always describes the full clustering.

The chart plots available Silhouette and ARI values. Results are overwritten
when the evaluator is run again with the same output paths.

The evaluator also saves a separate PCA 2D visualization for each dataset to
`results\<dataset>_pca.png`. When target labels are available, the figure shows
two panels: one colored by the DCA clusters and one by the true labels. PCA is
fit on a reproducible sample of up to 5,000 rows for large datasets; the plot
is for visualization only and does not affect clustering or metric values.

## References

1. Le Thi Hoai An, Le Hoai Minh, and Pham Dinh Tao. “New and efficient DCA
   based algorithms for minimum sum-of-squares clustering.” *Pattern
   Recognition*, 47(1), 388–401, 2014.
   [https://doi.org/10.1016/j.patcog.2013.07.012](https://doi.org/10.1016/j.patcog.2013.07.012)
2. Le Thi Hoai An and Pham Dinh Tao. “Minimum Sum-of-Squares Clustering by DC
   Programming and DCA.” In *ICIC 2009*, Lecture Notes in Computer Science,
   vol. 5755, pp. 327–340, Springer, 2009.
