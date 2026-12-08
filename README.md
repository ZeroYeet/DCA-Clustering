# DCA Clustering

A Python project for clustering CSV data with IP-DCA (Inertial Proximal DCA). It includes data preprocessing, DCA evaluation, DCA/K-means/FCM comparison, and elbow-method cluster-count estimation.

## Installation

Python 3.10 or later is required:

```powershell
python -m pip install numpy scikit-learn matplotlib tabulate
```

Place CSV files in `data\`. The scripts support both headed and headerless CSV files:

```text
data\
  bankCustomers.csv
  bankVN80k.csv
  CC.csv
```

## Evaluate DCA

Evaluate all datasets:

```powershell
python evaluate_dca.py
```

Evaluate one dataset:

```powershell
python evaluate_dca.py --dataset bankVN80k
```

Select a target column by name or by its zero-based index:

```powershell
python evaluate_dca.py --dataset churn --target-column cluster_group
python evaluate_dca.py --dataset churn --target-column 24
```

For unlabeled data, omit the target column and specify the cluster count:

```powershell
python evaluate_dca.py --dataset churn --no-target --n-clusters 3
```

Use a headerless CSV:

```powershell
python evaluate_dca.py --dataset my_data --no-header --no-target --n-clusters 3
```

## Compare Algorithms

Compare DCA, K-means, and FCM:

```powershell
python compare.py --dataset bankVN80k
```

The comparison is saved to `results\<dataset>_dca_kmeans_fcm_comparison.csv` by default:

```powershell
python compare.py --dataset churn --no-target --n-clusters 3 --fuzziness 2.0
```

## Estimate the Cluster Count

```powershell
python elbow_dca.py --dataset bankVN80k --target-column cluster_group
```

Use a custom search range:

```powershell
python elbow_dca.py --dataset bankVN80k --no-target --min-k 2 --max-k 8 --sample-size 10000 --n-init 5
```

By default, the script tests `K=2..10`, uses up to 5,000 rows, and runs three initializations for each K.

## Common Options

| Option | Description |
| --- | --- |
| `--dataset NAME` | Dataset filename without `.csv`; use `all` for every dataset |
| `--target-column NAME_OR_INDEX` | Target column name or zero-based index |
| `--no-target` | Exclude the target column from features |
| `--n-clusters N` | Cluster count; required with `--no-target` |
| `--no-header` | Treat the CSV as headerless |
| `--t VALUE` | DCA penalty parameter; default: `10` |
| `--n-init N` | Number of initializations; default: `10` |
| `--max-iter N` | Maximum iterations; default: `1000` |
| `--tol VALUE` | Convergence tolerance; default: `1e-6` |
| `--random-state N` | Random seed; default: `42` |
| `--no-vns` | Disable VNS optimization |
| `--output PATH` | CSV output path |
| `--plot PATH` | Chart output path |

Run `-h` on each script for the complete option list:

```powershell
python evaluate_dca.py -h
python compare.py -h
python elbow_dca.py -h
```

## Results

DCA writes CSV files and charts to `results\`, along with a 2D PCA image for each dataset.

- `soft_mssc`: MSSC objective value using the soft membership matrix.
- `hard_mssc`: Squared-distance sum after hard assignments and centroid recomputation.
- `penalty`: Fractional membership penalty; lower values are closer to hard clustering.
- `silhouette`: Cluster cohesion and separation; higher is better.
- `davies_bouldin`: Similarity between clusters; lower is better.
- `adjusted_rand_index`: Agreement with true labels, adjusted for chance; higher is better.

In an interactive terminal, the program may suggest the smallest feature set that represents at least 95% of ranked PCA importance. Select `c` to use the reduced set or `k` to keep all features.

## References

1. Le Thi Hoai An, Le Hoai Minh, and Pham Dinh Tao, “New and efficient DCA based algorithms for minimum sum-of-squares clustering,” *Pattern Recognition*, 47(1), 388–401, 2014. https://doi.org/10.1016/j.patcog.2013.07.012
2. Le Thi Hoai An and Pham Dinh Tao, “Minimum Sum-of-Squares Clustering by DC Programming and DCA,” *ICIC 2009*, LNCS 5755, 327–340, Springer, 2009.
