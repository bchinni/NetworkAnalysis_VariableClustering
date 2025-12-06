# Algorithm Documentation

## Overview

This document provides detailed information about the statistical methods and algorithms used in the variable clustering analysis.

## Statistical Methods

### 1. Pairwise Association Testing

The algorithm computes pairwise associations between all variables, selecting the appropriate statistical test based on variable types:

#### Numeric-Numeric Pairs

**Method**: Spearman's rank correlation coefficient

**Effect Size**: ρ² (squared correlation coefficient)

**Test Statistic**: 
```
ρ = Spearman correlation coefficient
Effect Size = ρ²
```

**Properties**:
- Non-parametric (doesn't assume normality)
- Robust to outliers
- Captures monotonic relationships
- Range: [0, 1]

#### Categorical-Categorical Pairs

**Method**: Chi-square test of independence with Cramér's V

**Effect Size**: Bias-corrected Cramér's V (Bergsma & Wicher, 2013)

**Formulation**:
```
χ² = chi-square statistic
n = sample size
φ² = χ²/n
r = number of rows
c = number of columns

# Bergsma correction
φ²_corrected = φ² - (r-1)(c-1)/(n-1)
r_squiggle = r - (r-1)²/(n-1)
c_squiggle = c - (c-1)²/(n-1)

Cramér's V = √(φ²_corrected / min(r_squiggle-1, c_squiggle-1))
```

**Properties**:
- Corrects for small sample bias
- More accurate than standard Cramér's V
- Range: [0, 1]

#### Numeric-Categorical Pairs

**Method**: Kruskal-Wallis H test with pairwise Mann-Whitney U tests

**Effect Size**: Normalized maximum pairwise Z-score

**Formulation**:
```
1. Overall test: Kruskal-Wallis H test → p-value
2. Pairwise comparisons: Mann-Whitney U tests
   For each pair of groups (a, b):
   U = Mann-Whitney U statistic
   μ_U = n_a × n_b / 2
   σ_U = √(n_a × n_b × (n_a + n_b + 1) / 12)
   Z = (U - μ_U) / σ_U
   
3. Effect size = (max|Z|)² / n
```

**Properties**:
- Non-parametric (no normality assumption)
- Handles multiple groups
- Effect size captures maximum pairwise difference
- Range: [0, ∞), typically [0, 1]

### 2. Multiple Testing Correction

When testing k = n(n-1)/2 pairs from n variables, we must correct for multiple comparisons.

#### False Discovery Rate (FDR) - Benjamini-Hochberg

**Default method**: Controls expected proportion of false discoveries

**Procedure**:
1. Order p-values: p₁ ≤ p₂ ≤ ... ≤ pₖ
2. Find largest i such that: pᵢ ≤ (i/k) × α
3. Reject hypotheses 1, 2, ..., i

**Advantages**:
- More powerful than Bonferroni
- Controls FDR rather than FWER
- Better for exploratory analysis

#### Other Methods

**Bonferroni**: p_adj = min(p × k, 1)
- Most conservative
- Controls family-wise error rate (FWER)

**Holm-Bonferroni**: Sequential rejection
- Less conservative than Bonferroni
- Still controls FWER

## Graph Construction

### 3. Edge Weight Calculation

Significant associations (p_adj < α) become edges in an undirected graph.

**Weight Formula**:
```
w = (1 - effect_size) / effect_size
```

**Rationale**:
- Larger effect sizes → smaller weights
- MST algorithm finds minimum weight edges
- Preserves strongest associations in spanning tree

**Properties**:
- effect_size ∈ [0, 1] → w ∈ [0, ∞)
- effect_size = 0.5 → w = 1
- effect_size → 1 → w → 0
- effect_size → 0 → w → ∞

### 4. Minimum Spanning Tree (MST)

**Algorithm**: Kruskal's or Prim's algorithm (NetworkX implementation)

**Purpose**:
- Reduces graph complexity: |E| = |V| - 1
- Preserves strongest associations
- Creates hierarchical structure
- Eliminates redundant edges

**Properties**:
- Connected: All nodes reachable
- Acyclic: No loops
- Minimal: Sum of edge weights is minimized
- Unique if all edge weights are distinct

### 5. Community Detection

**Algorithm**: Louvain method (Blondel et al., 2008)

**Objective**: Maximize modularity Q

**Modularity Formula**:
```
Q = (1/2m) Σᵢⱼ [Aᵢⱼ - (kᵢkⱼ/2m)] δ(cᵢ, cⱼ)

where:
- Aᵢⱼ = adjacency matrix (weighted)
- kᵢ = sum of weights of edges incident to node i
- m = sum of all edge weights
- cᵢ = community of node i
- δ(cᵢ, cⱼ) = 1 if cᵢ = cⱼ, else 0
```

**Algorithm Steps**:
1. Initialize: Each node in own community
2. For each node i:
   - Remove i from its community
   - Try placing i in each neighbor's community
   - Calculate ΔQ for each move
   - Place i in community with highest positive ΔQ
3. Repeat until convergence (no ΔQ > 0)
4. Create super-graph: Communities become nodes
5. Repeat algorithm on super-graph
6. Unravel to get final communities

**Properties**:
- Fast: O(n log n) on sparse graphs
- Hierarchical: Multiple resolution levels
- Deterministic or stochastic depending on implementation
- Optimal for modularity (local optimum)

### 6. Iterative Refinement

**Problem**: Some clusters may be isolated (no inter-cluster connections)

**Solution**: Iterative removal

**Procedure**:
```python
while True:
    1. Build induced meta-graph:
       - Nodes = clusters
       - Edges = inter-cluster connections in MST
    
    2. Find isolated clusters:
       - Clusters not appearing in meta-graph edges
    
    3. If no isolated clusters:
       break  # Convergence
    
    4. Remove variables in isolated clusters
    5. Rebuild MST and communities
```

**Rationale**:
- Ensures all clusters are connected in meta-graph
- Removes spurious clusters
- Creates hierarchical cluster structure

## Cluster Characterization

### 7. Betweenness Centrality

**Definition**: Fraction of shortest paths passing through a cluster

**Formula** (for cluster c in meta-graph):
```
BC(c) = Σₛ≠ᵥ≠ₜ (σₛₜ(c) / σₛₜ)

where:
- σₛₜ = total number of shortest paths from s to t
- σₛₜ(c) = number of those paths passing through c
```

**Interpretation**:
- High BC: "Bridge" clusters connecting different parts
- Low BC: Peripheral or isolated clusters
- Identifies structurally important clusters

**Normalization**:
```
BC_normalized = BC / [(N-1)(N-2)/2]

where N = number of clusters
```

### 8. Pseudodomain Assignment

**Purpose**: Characterize cluster biological function

**Algorithm**:
```python
for each cluster c:
    1. Get all variables in c
    2. Look up biological domains for each variable
    3. Compute domain frequency distribution
    
    4. If "OUTCOME" domain > 0%:
        pseudodomain = "OUTCOME"
    else:
        pseudodomain = all domains with frequency ≥ 20%
```

**Output**:
- Single domain: Cluster is specialized
- Multiple domains: Cluster is mixed/integrative
- Empty: Cluster has no domain annotations

## Computational Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Pairwise tests | O(n² × m) | n = variables, m = observations |
| MST construction | O(E log V) | E = edges, V = nodes |
| Community detection | O(n log n) | On sparse graphs |
| Betweenness centrality | O(V × E) | V = clusters, E = inter-cluster edges |
| **Total** | **O(n² × m)** | Dominated by pairwise testing |

## Parallelization

The algorithm parallelizes the most expensive operation (pairwise testing) using joblib:

```python
results = Parallel(n_jobs=-1)(
    delayed(compute_pair)(i, j) 
    for i, j in all_pairs
)
```

**Speedup**: Near-linear with number of cores for large datasets

## References

1. **Bergsma, W., & Wicher, M.** (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society*, 42(3), 323-328.

2. **Blondel, V. D., Guillaume, J. L., Lambiotte, R., & Lefebvre, E.** (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008.

3. **Benjamini, Y., & Hochberg, Y.** (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, 57(1), 289-300.

4. **Kruskal, W. H., & Wallis, W. A.** (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association*, 47(260), 583-621.

5. **Mann, H. B., & Whitney, D. R.** (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals of Mathematical Statistics*, 18(1), 50-60.

## Implementation Notes

### Numerical Stability

- Replace zero effect sizes with 1e-12 to avoid division by zero
- Use `nan_policy='omit'` in statistical tests
- Handle empty contingency tables gracefully

### Edge Cases

- **Constant variables**: Excluded (nunique ≤ 1)
- **Insufficient data**: Pairs with < 3 observations → NaN
- **No significant associations**: Raise informative error
- **Isolated nodes**: Removed iteratively until all connected

### Performance Optimization

- **Sparse graphs**: Use scipy.sparse for large n
- **Parallel processing**: joblib with shared memory
- **Early stopping**: Skip pairs with missing data > threshold