# Variable Clustering Analysis

A Python implementation of network-based variable clustering using minimum spanning trees and community detection algorithms. This tool identifies groups of highly associated variables in multivariate datasets through statistical association measures and graph-theoretic methods.

## Features

- **Multi-type Variable Support**: Handles numeric, categorical, and mixed variable types
- **Robust Statistical Tests**: 
  - Spearman correlation for numeric-numeric pairs
  - Chi-square test with Cramér's V for categorical-categorical pairs
  - Kruskal-Wallis with Mann-Whitney U for numeric-categorical pairs
- **Network-Based Clustering**: Uses minimum spanning trees (MST) and Louvain community detection
- **Multiple Testing Correction**: FDR, Bonferroni, and other correction methods
- **Parallel Processing**: Leverages joblib for efficient pairwise computation
- **Visualization Support**: Exports GraphML files for network visualization
- **Bootstrap Support**: Enables stability analysis through repeated sampling

## Installation

### Requirements

```bash
pip install numpy pandas scipy networkx python-louvain statsmodels scikit-learn joblib
```

### Dependencies

- Python >= 3.7
- numpy >= 1.19
- pandas >= 1.2
- scipy >= 1.6
- networkx >= 2.5
- python-louvain >= 0.15
- statsmodels >= 0.12
- scikit-learn >= 0.24
- joblib >= 1.0

## Quick Start

```python
import pandas as pd
from cluster import cluster

# Load your data
df = pd.read_csv('your_data.csv')

# Run clustering analysis
results = cluster(
    df=df,
    outcomeVar='target_variable',
    IDVar='patient_id',
    pMax=0.05,
    outPath='./results'
)

# Results contains list of (variable_name, cluster_id) tuples
for var, cluster_id in results:
    print(f"{var} -> Cluster {cluster_id}")
```

## Usage

### Basic Example

```python
from cluster import cluster

# Minimal usage
node_assignments = cluster(
    df=my_dataframe,
    outcomeVar='outcome',
    outPath='./output'
)
```

### Advanced Example

```python
# With all options
node_assignments = cluster(
    df=my_dataframe,
    dataName='MyStudy',
    subset='Training',
    outcomeVar='disease_status',
    IDVar='patient_id',
    rmVar=['unwanted_var1', 'unwanted_var2'],
    sampleSize=1000,  # Subsample to 1000 observations
    domains=domain_df,  # DataFrame with VARIABLE and BIOLOGICAL.DOMAIN columns
    corrMethod='fdr',  # Multiple testing correction
    flag_incOutc=True,  # Include outcome in analysis
    pMax=0.05,  # Significance threshold
    outPath='./results',
    n_jobs=-1  # Use all CPU cores
)
```

### Bootstrap Analysis

```python
# For stability assessment
for i in range(100):
    cluster(
        df=df,
        outcomeVar='outcome',
        flag_bootstrap=True,
        iter=i,
        outPath='./bootstrap_results'
    )
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | DataFrame | Required | Input dataframe with variables to cluster |
| `dataName` | str | '' | Name of dataset for labeling |
| `subset` | str | 'ALL DATA' | Subset identifier for output files |
| `outcomeVar` | str | 'OUTCOME' | Name of outcome variable |
| `IDVar` | str | 'ID' | Name of ID variable to exclude |
| `rmVar` | List[str] | None | Variables to remove from analysis |
| `sampleSize` | int | None | Subsample size (stratified by outcome) |
| `domains` | DataFrame | None | Variable domain annotations |
| `corrMethod` | str | 'fdr' | Multiple testing correction method |
| `flag_postimp` | bool | True | Post-imputation flag |
| `flag_incOutc` | bool | True | Include outcome variable |
| `flag_bootstrap` | bool | False | Bootstrap mode |
| `iter` | int | None | Bootstrap iteration number |
| `pMax` | float | 0.05 | P-value significance threshold |
| `outPath` | str | './Output' | Output directory path |
| `n_jobs` | int | -1 | Number of parallel jobs |

## Output Files

The function generates several output files in the specified `outPath`:

### Standard Mode (`flag_bootstrap=False`)

- `clustersFullSet_{outcomeVar}_{subset}.csv`: Variable-to-cluster assignments
- `betweenness_{outcomeVar}_{subset}.csv`: Cluster betweenness centrality scores
- `MST_{outcomeVar}_{subset}.graphml`: Minimum spanning tree (GraphML format)
- `induced_{outcomeVar}_{subset}.graphml`: Induced cluster graph (GraphML format)
- `shinyInput_{outcomeVar}_{subset}.pkl`: Python pickle with graph objects

### Bootstrap Mode (`flag_bootstrap=True`)

- `bsClusters/clustersTrainOnly_{outcomeVar}_{subset}_{iter}.csv`
- `bsClusters/betweenness_{outcomeVar}_{subset}_{iter}.csv`

## Algorithm Overview

1. **Pairwise Association Testing**
   - Compute effect sizes and p-values for all variable pairs
   - Select appropriate test based on variable types
   
2. **Multiple Testing Correction**
   - Apply FDR or other correction methods
   - Filter to significant associations

3. **Graph Construction**
   - Build weighted graph from significant associations
   - Edge weights = (1 - effect_size) / effect_size

4. **Minimum Spanning Tree**
   - Extract MST to reduce graph complexity
   - Preserves strongest associations

5. **Community Detection**
   - Apply Louvain algorithm to identify clusters
   - Uses effect sizes as edge weights

6. **Refinement**
   - Iteratively remove isolated clusters
   - Ensure all clusters are connected in meta-graph

7. **Characterization**
   - Compute betweenness centrality for clusters
   - Assign pseudodomains based on variable annotations

## Visualization

The exported GraphML files can be visualized using:

- [Gephi](https://gephi.org/)
- [Cytoscape](https://cytoscape.org/)
- [yEd](https://www.yworks.com/products/yed)
- Python with NetworkX/Matplotlib

Example visualization in Python:

```python
import networkx as nx
import matplotlib.pyplot as plt

# Load MST
G = nx.read_graphml('./results/MST_outcome_ALL DATA.graphml')

# Visualize
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color='lightblue', 
        node_size=500, font_size=8, font_weight='bold')
plt.show()
```

## Performance Tips

1. **Parallel Processing**: Set `n_jobs=-1` to use all CPU cores
2. **Large Datasets**: Use `sampleSize` parameter to subsample
3. **Memory**: For datasets with 1000+ variables, consider increasing available RAM
4. **Speed**: Categorical variables with many levels may slow computation

## Troubleshooting

### "No significant pairs found"
- Increase `pMax` threshold
- Check if variables have sufficient variance
- Try different `corrMethod` (e.g., 'bonferroni' → 'fdr')

### "No valid variable pairs found"
- Ensure variables have more than 1 unique value
- Check for excessive missing data
- Verify variable types are correctly detected

### Memory errors
- Reduce dataset size using `sampleSize`
- Decrease `n_jobs` to reduce parallel memory usage
- Remove high-cardinality categorical variables


## Acknowledgments

- Based on network-based clustering methodology
- Community detection via python-louvain package
- Statistical tests from scipy and statsmodels