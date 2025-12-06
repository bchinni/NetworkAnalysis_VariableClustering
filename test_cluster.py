"""
Unit tests for cluster module
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path

from cluster import (
    cluster,
    _is_categorical,
    _compute_numeric_numeric,
    _compute_factor_factor,
    _compute_numeric_factor,
    _compute_pair
)


@pytest.fixture
def sample_data():
    """Generate sample dataset for testing"""
    np.random.seed(42)
    n = 100
    
    data = {
        'ID': [f'ID_{i}' for i in range(n)],
        'outcome': np.random.binomial(1, 0.3, n),
        'num1': np.random.randn(n),
        'num2': np.random.randn(n),
        'cat1': np.random.choice(['A', 'B', 'C'], n),
        'cat2': np.random.choice(['X', 'Y'], n),
    }
    
    # Add correlated numeric variables
    base = np.random.randn(n)
    data['num3'] = base + np.random.randn(n) * 0.3
    data['num4'] = base + np.random.randn(n) * 0.3
    
    return pd.DataFrame(data)


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


class TestHelperFunctions:
    """Test helper functions"""
    
    def test_is_categorical(self):
        """Test categorical detection"""
        assert _is_categorical(pd.Series(['A', 'B', 'C']))
        assert _is_categorical(pd.Series([True, False, True]))
        assert _is_categorical(pd.Categorical(['A', 'B', 'C']))
        assert not _is_categorical(pd.Series([1, 2, 3]))
        assert not _is_categorical(pd.Series([1.1, 2.2, 3.3]))
    
    def test_compute_numeric_numeric(self):
        """Test numeric-numeric correlation"""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        eff, p = _compute_numeric_numeric(x, y)
        
        assert 0 <= eff <= 1
        assert 0 <= p <= 1
        assert eff > 0.9  # Perfect correlation should have high effect size
    
    def test_compute_numeric_numeric_insufficient_data(self):
        """Test with insufficient data"""
        x = np.array([1, 2])
        y = np.array([2, 4])
        
        eff, p = _compute_numeric_numeric(x, y)
        
        assert np.isnan(eff)
        assert np.isnan(p)
    
    def test_compute_factor_factor(self):
        """Test categorical-categorical association"""
        x = pd.Categorical(['A', 'A', 'B', 'B', 'C', 'C'])
        y = pd.Categorical(['X', 'Y', 'X', 'Y', 'X', 'Y'])
        
        eff, p = _compute_factor_factor(x, y)
        
        assert 0 <= eff <= 1
        assert 0 <= p <= 1
    
    def test_compute_numeric_factor(self):
        """Test numeric-categorical association"""
        numeric = np.array([1, 2, 3, 10, 11, 12])
        factor = pd.Categorical(['A', 'A', 'A', 'B', 'B', 'B'])
        
        eff, p = _compute_numeric_factor(numeric, factor)
        
        assert 0 <= eff <= 1
        assert 0 <= p <= 1
    
    def test_compute_pair_numeric_numeric(self, sample_data):
        """Test pairwise computation for numeric variables"""
        result = _compute_pair(
            'num1', 'num2',
            sample_data['num1'],
            sample_data['num2']
        )
        
        assert result[0] == 'num1'
        assert result[1] == 'num2'
        assert not np.isnan(result[2])  # effect size
        assert not np.isnan(result[3])  # p-value
    
    def test_compute_pair_with_missing_data(self):
        """Test pairwise computation with NaN values"""
        s1 = pd.Series([1, 2, np.nan, 4, 5])
        s2 = pd.Series([2, 4, 6, np.nan, 10])
        
        result = _compute_pair('var1', 'var2', s1, s2)
        
        # Should still compute on valid pairs
        assert not np.isnan(result[2])


class TestClusterFunction:
    """Test main cluster function"""
    
    def test_basic_clustering(self, sample_data, temp_output_dir):
        """Test basic clustering functionality"""
        results = cluster(
            df=sample_data,
            outcomeVar='outcome',
            IDVar='ID',
            pMax=0.5,  # Lenient for test data
            outPath=temp_output_dir
        )
        
        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(item, tuple) and len(item) == 2 for item in results)
        
        # Check output files exist
        output_path = Path(temp_output_dir)
        assert (output_path / 'clustersFullSet_outcome_ALL DATA.csv').exists()
        assert (output_path / 'betweenness_outcome_ALL DATA.csv').exists()
    
    def test_clustering_with_variable_removal(self, sample_data, temp_output_dir):
        """Test clustering with variable removal"""
        results = cluster(
            df=sample_data,
            outcomeVar='outcome',
            IDVar='ID',
            rmVar=['cat1', 'cat2'],
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        # Ensure removed variables are not in results
        var_names = [var for var, _ in results]
        assert 'cat1' not in var_names
        assert 'cat2' not in var_names
    
    def test_clustering_with_subsampling(self, sample_data, temp_output_dir):
        """Test clustering with subsampling"""
        results = cluster(
            df=sample_data,
            outcomeVar='outcome',
            IDVar='ID',
            sampleSize=50,
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        assert isinstance(results, list)
        assert len(results) > 0
    
    def test_clustering_without_outcome(self, sample_data, temp_output_dir):
        """Test clustering excluding outcome variable"""
        results = cluster(
            df=sample_data,
            outcomeVar='outcome',
            IDVar='ID',
            flag_incOutc=False,
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        var_names = [var for var, _ in results]
        assert 'outcome' not in var_names
    
    def test_clustering_bootstrap_mode(self, sample_data, temp_output_dir):
        """Test clustering in bootstrap mode"""
        results = cluster(
            df=sample_data,
            outcomeVar='outcome',
            IDVar='ID',
            flag_bootstrap=True,
            iter=1,
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        # Check bootstrap output directory and files
        bs_dir = Path(temp_output_dir) / 'bsClusters'
        assert bs_dir.exists()
        assert (bs_dir / 'clustersTrainOnly_outcome_ALL DATA_1.csv').exists()
    
    def test_insufficient_variables_error(self, temp_output_dir):
        """Test error handling with insufficient variables"""
        df = pd.DataFrame({
            'ID': [1, 2, 3],
            'var1': [1, 2, 3]
        })
        
        with pytest.raises(ValueError, match="at least two variables"):
            cluster(
                df=df,
                IDVar='ID',
                outPath=temp_output_dir
            )
    
    def test_no_significant_pairs_error(self, temp_output_dir):
        """Test error handling when no significant pairs found"""
        # Create data with no associations
        np.random.seed(42)
        df = pd.DataFrame({
            'ID': range(50),
            'var1': np.random.randn(50),
            'var2': np.random.randn(50),
            'var3': np.random.randn(50),
        })
        
        with pytest.raises(RuntimeError, match="No significant pairs"):
            cluster(
                df=df,
                IDVar='ID',
                pMax=0.001,  # Very strict threshold
                outPath=temp_output_dir
            )
    
    def test_different_correction_methods(self, sample_data, temp_output_dir):
        """Test different multiple testing correction methods"""
        methods = ['fdr', 'bonferroni', 'holm']
        
        for method in methods:
            try:
                results = cluster(
                    df=sample_data,
                    outcomeVar='outcome',
                    IDVar='ID',
                    corrMethod=method,
                    pMax=0.5,
                    outPath=temp_output_dir
                )
                assert isinstance(results, list)
            except RuntimeError:
                # Some methods might be too strict for test data
                pass
    
    def test_with_domains(self, sample_data, temp_output_dir):
        """Test clustering with domain annotations"""
        domains = pd.DataFrame({
            'VARIABLE': ['num1', 'num2', 'num3', 'num4'],
            'BIOLOGICAL.DOMAIN': ['Domain1', 'Domain1', 'Domain2', 'Domain2']
        })
        
        results = cluster(
            df=sample_data,
            outcomeVar='outcome',
            IDVar='ID',
            domains=domains,
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        assert isinstance(results, list)
        # Check that pickle file was created
        assert (Path(temp_output_dir) / 'shinyInput_outcome_ALL DATA.pkl').exists()


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_single_unique_value(self, temp_output_dir):
        """Test handling of constant variables"""
        df = pd.DataFrame({
            'ID': range(50),
            'const': [1] * 50,  # Constant variable
            'var1': np.random.randn(50),
            'var2': np.random.randn(50),
        })
        
        # Should handle gracefully by excluding constant variable
        results = cluster(
            df=df,
            IDVar='ID',
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        var_names = [var for var, _ in results]
        assert 'const' not in var_names
    
    def test_high_missing_data(self, temp_output_dir):
        """Test handling of high missing data"""
        df = pd.DataFrame({
            'ID': range(100),
            'var1': [np.nan] * 80 + list(np.random.randn(20)),
            'var2': list(np.random.randn(100)),
            'var3': list(np.random.randn(100)),
        })
        
        # Should handle by computing on available data
        results = cluster(
            df=df,
            IDVar='ID',
            pMax=0.5,
            outPath=temp_output_dir
        )
        
        assert isinstance(results, list)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])