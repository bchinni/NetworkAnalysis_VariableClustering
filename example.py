"""
Example usage of the cluster analysis module
"""

import pandas as pd
import numpy as np
from cluster import cluster

# Example 1: Generate synthetic data
def generate_sample_data(n_samples=500, n_vars=50):
    """Generate synthetic mixed-type dataset"""
    np.random.seed(42)
    
    data = {}
    
    # Add ID column
    data['ID'] = [f'ID_{i:04d}' for i in range(n_samples)]
    
    # Add outcome variable (binary)
    data['outcome'] = np.random.binomial(1, 0.3, n_samples)
    
    # Add correlated numeric variables (3 clusters)
    for cluster in range(3):
        base = np.random.randn(n_samples)
        for i in range(5):
            noise = np.random.randn(n_samples) * 0.3
            data[f'num_c{cluster}_v{i}'] = base + noise
    
    # Add correlated categorical variables (2 clusters)
    for cluster in range(2):
        base = np.random.choice(['A', 'B', 'C'], n_samples)
        for i in range(4):
            # Add some noise by randomly changing 20% of values
            noisy = base.copy()
            mask = np.random.rand(n_samples) < 0.2
            noisy[mask] = np.random.choice(['A', 'B', 'C'], mask.sum())
            data[f'cat_c{cluster}_v{i}'] = noisy
    
    # Add some random noise variables
    for i in range(10):
        data[f'noise_{i}'] = np.random.randn(n_samples)
    
    return pd.DataFrame(data)


def example_basic():
    """Example 1: Basic usage"""
    print("=" * 60)
    print("Example 1: Basic Usage")
    print("=" * 60)
    
    # Generate data
    df = generate_sample_data(n_samples=300, n_vars=30)
    print(f"\nGenerated dataset with {df.shape[0]} rows and {df.shape[1]} columns")
    
    # Run clustering
    results = cluster(
        df=df,
        outcomeVar='outcome',
        IDVar='ID',
        pMax=0.05,
        outPath='./example_output/basic'
    )
    
    # Print results
    print(f"\nFound {len(set(c for _, c in results))} clusters")
    print("\nFirst 10 variable assignments:")
    for var, cluster_id in results[:10]:
        print(f"  {var} -> Cluster {cluster_id}")
    
    return results


def example_with_domains():
    """Example 2: With biological domain annotations"""
    print("\n" + "=" * 60)
    print("Example 2: With Domain Annotations")
    print("=" * 60)
    
    # Generate data
    df = generate_sample_data(n_samples=300, n_vars=30)
    
    # Create domain annotations
    domains_data = []
    for col in df.columns:
        if col in ['ID', 'outcome']:
            continue
        if 'num_c0' in col:
            domain = 'Metabolic'
        elif 'num_c1' in col:
            domain = 'Inflammatory'
        elif 'num_c2' in col:
            domain = 'Cardiovascular'
        elif 'cat_c0' in col:
            domain = 'Clinical'
        elif 'cat_c1' in col:
            domain = 'Demographic'
        else:
            domain = 'Other'
        
        domains_data.append({'VARIABLE': col, 'BIOLOGICAL.DOMAIN': domain})
    
    domains_df = pd.DataFrame(domains_data)
    print(f"\nCreated domain annotations for {len(domains_df)} variables")
    print(domains_df['BIOLOGICAL.DOMAIN'].value_counts())
    
    # Run clustering with domains
    results = cluster(
        df=df,
        outcomeVar='outcome',
        IDVar='ID',
        domains=domains_df,
        pMax=0.05,
        outPath='./example_output/with_domains'
    )
    
    print(f"\nFound {len(set(c for _, c in results))} clusters")
    
    return results


def example_variable_removal():
    """Example 3: Removing specific variables"""
    print("\n" + "=" * 60)
    print("Example 3: Variable Removal")
    print("=" * 60)
    
    # Generate data
    df = generate_sample_data(n_samples=300, n_vars=30)
    
    # Remove all noise variables
    noise_vars = [col for col in df.columns if 'noise' in col]
    print(f"\nRemoving {len(noise_vars)} noise variables")
    
    results = cluster(
        df=df,
        outcomeVar='outcome',
        IDVar='ID',
        rmVar=noise_vars,
        pMax=0.05,
        outPath='./example_output/filtered'
    )
    
    print(f"\nFound {len(set(c for _, c in results))} clusters")
    
    return results


def example_subsampling():
    """Example 4: Subsampling large dataset"""
    print("\n" + "=" * 60)
    print("Example 4: Subsampling")
    print("=" * 60)
    
    # Generate larger dataset
    df = generate_sample_data(n_samples=1000, n_vars=50)
    print(f"\nGenerated large dataset: {df.shape[0]} rows")
    
    # Subsample to 300 observations (stratified by outcome)
    results = cluster(
        df=df,
        outcomeVar='outcome',
        IDVar='ID',
        sampleSize=300,
        pMax=0.05,
        outPath='./example_output/subsampled'
    )
    
    print(f"Analysis completed on subsample of 300 observations")
    print(f"Found {len(set(c for _, c in results))} clusters")
    
    return results


def example_different_correction():
    """Example 5: Different multiple testing correction methods"""
    print("\n" + "=" * 60)
    print("Example 5: Different Correction Methods")
    print("=" * 60)
    
    # Generate data
    df = generate_sample_data(n_samples=300, n_vars=30)
    
    methods = ['fdr', 'bonferroni', 'holm']
    
    for method in methods:
        print(f"\n--- Using {method} correction ---")
        try:
            results = cluster(
                df=df,
                outcomeVar='outcome',
                IDVar='ID',
                corrMethod=method,
                pMax=0.05,
                outPath=f'./example_output/{method}'
            )
            print(f"Found {len(set(c for _, c in results))} clusters")
        except RuntimeError as e:
            print(f"Error: {e}")


def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("VARIABLE CLUSTERING EXAMPLES")
    print("=" * 60)
    
    # Run examples
    example_basic()
    example_with_domains()
    example_variable_removal()
    example_subsampling()
    example_different_correction()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("Check ./example_output/ directory for results")
    print("=" * 60)


if __name__ == '__main__':
    main()