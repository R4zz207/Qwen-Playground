"""
Unit tests for the Tenor Basis Risk Analysis application.

Tests cover data loading, analytics, and portfolio engine functionality.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import DataLoader, CSVDataSource, generate_mock_data
from analytics import AnalyticsEngine, QuantileResult
from portfolio_engine import PortfolioEngine, generate_mock_sensitivities


class TestDataLoader:
    """Tests for the DataLoader class."""
    
    def test_generate_mock_data(self, tmp_path):
        """Test mock data generation."""
        output_file = tmp_path / "test_rates.csv"
        df = generate_mock_data(start_date="2023-01-01", end_date="2023-12-31", output_path=output_file)
        
        assert len(df) > 0
        assert 'Date' in df.columns
        assert 'EURIBOR_6M' in df.columns
        assert 'ESTR' in df.columns
        assert output_file.exists()
    
    def test_load_from_csv(self, tmp_path):
        """Test loading data from CSV."""
        # Generate mock data
        output_file = tmp_path / "test_rates.csv"
        generate_mock_data(start_date="2023-01-01", end_date="2023-06-30", output_path=output_file)
        
        loader = DataLoader()
        loader.load_from_csv(output_file)
        
        data = loader.get_data()
        assert len(data) > 0
        assert 'EURIBOR_1M' in data.columns
    
    def test_calculate_spreads(self, tmp_path):
        """Test spread calculation."""
        output_file = tmp_path / "test_rates.csv"
        generate_mock_data(start_date="2023-01-01", end_date="2023-06-30", output_path=output_file)
        
        loader = DataLoader()
        loader.load_from_csv(output_file)
        loader.calculate_spreads()
        
        spreads = loader.get_spreads()
        assert 'SPREAD_1M' in spreads.columns
        assert 'SPREAD_6M' in spreads.columns
        
        # Spreads should be positive (Euribor > €STR typically)
        assert (spreads['SPREAD_6M'] > 0).all()
    
    def test_get_spread_series(self, tmp_path):
        """Test getting individual spread series."""
        output_file = tmp_path / "test_rates.csv"
        generate_mock_data(start_date="2023-01-01", end_date="2023-06-30", output_path=output_file)
        
        loader = DataLoader()
        loader.load_from_csv(output_file)
        loader.calculate_spreads()
        
        series = loader.get_spread_series('6M')
        assert len(series) > 0
        assert series.name == 'SPREAD_6M'
    
    def test_missing_columns_raises_error(self, tmp_path):
        """Test that missing columns raise an error."""
        # Create incomplete CSV
        incomplete_df = pd.DataFrame({
            'Date': pd.date_range('2023-01-01', periods=10),
            'EURIBOR_6M': [0.01] * 10
        })
        output_file = tmp_path / "incomplete.csv"
        incomplete_df.to_csv(output_file, index=False)
        
        loader = DataLoader()
        with pytest.raises(ValueError, match="Missing required columns"):
            loader.load_from_csv(output_file)


class TestAnalyticsEngine:
    """Tests for the AnalyticsEngine class."""
    
    @pytest.fixture
    def sample_spreads(self, tmp_path):
        """Create sample spread data for testing."""
        output_file = tmp_path / "test_rates.csv"
        generate_mock_data(start_date="2023-01-01", end_date="2024-12-31", output_path=output_file)
        
        loader = DataLoader()
        loader.load_from_csv(output_file)
        loader.calculate_spreads()
        
        return loader.get_spreads()
    
    def test_set_spreads_data(self, sample_spreads):
        """Test setting spread data."""
        engine = AnalyticsEngine()
        engine.set_spreads_data(sample_spreads)
        
        assert engine.spreads_data is not None
        assert len(engine.spreads_data) > 0
    
    def test_calculate_spread_deltas(self, sample_spreads):
        """Test spread delta calculation."""
        engine = AnalyticsEngine()
        engine.set_spreads_data(sample_spreads)
        engine.calculate_spread_deltas([1, 10])
        
        assert 1 in engine.spread_deltas
        assert 10 in engine.spread_deltas
        
        # Deltas should have fewer rows than original (due to differencing)
        assert len(engine.spread_deltas[1]) < len(sample_spreads)
    
    def test_calculate_quantiles(self, sample_spreads):
        """Test quantile calculation."""
        engine = AnalyticsEngine()
        engine.set_spreads_data(sample_spreads)
        engine.calculate_spread_deltas([10])
        results = engine.calculate_quantiles(
            holding_period=10,
            confidence_levels=[0.95, 0.99, 0.999]
        )
        
        assert len(results) > 0
        
        # Check a specific result
        key = ('SPREAD_6M', 10, 0.999)
        if key in results:
            result = results[key]
            assert isinstance(result, QuantileResult)
            assert result.confidence_level == 0.999
            assert result.holding_period_days == 10
    
    def test_get_shock_scenarios(self, sample_spreads):
        """Test shock scenario extraction."""
        engine = AnalyticsEngine()
        engine.set_spreads_data(sample_spreads)
        
        shocks = engine.get_shock_scenarios(
            holding_period=10,
            confidence_level=0.999,
            tenors=['SPREAD_1M', 'SPREAD_6M']
        )
        
        assert 'SPREAD_1M' in shocks
        assert 'SPREAD_6M' in shocks
        
        # Shocks should be in basis points (reasonable range: 1-500 bp)
        for tenor, shock in shocks.items():
            assert 0 < shock < 500
    
    def test_statistics_summary(self, sample_spreads):
        """Test statistics summary generation."""
        engine = AnalyticsEngine()
        engine.set_spreads_data(sample_spreads)
        
        summary = engine.get_statistics_summary(holding_period=10)
        
        assert len(summary) > 0
        assert 'Tenor' in summary.columns
        assert 'Mean (bp)' in summary.columns
    
    def test_backtest_quantiles(self, sample_spreads):
        """Test quantile backtesting."""
        engine = AnalyticsEngine()
        engine.set_spreads_data(sample_spreads)
        
        backtest = engine.backtest_quantiles(
            holding_period=10,
            confidence_level=0.999
        )
        
        assert len(backtest) > 0
        
        for tenor, metrics in backtest.items():
            assert 'n_total' in metrics
            assert 'n_exceedances' in metrics
            assert 'actual_rate' in metrics


class TestPortfolioEngine:
    """Tests for the PortfolioEngine class."""
    
    @pytest.fixture
    def sample_sensitivities(self, tmp_path):
        """Create sample sensitivity data."""
        output_file = tmp_path / "test_sens.csv"
        generate_mock_sensitivities(n_portfolios=3, output_path=output_file)
        return output_file
    
    @pytest.fixture
    def sample_shocks(self):
        """Create sample shock scenarios."""
        return {
            'SPREAD_1M': 15.5,
            'SPREAD_3M': 25.3,
            'SPREAD_6M': 35.7,
            'SPREAD_12M': 45.2
        }
    
    def test_load_sensitivities(self, sample_sensitivities):
        """Test loading sensitivities from file."""
        engine = PortfolioEngine()
        engine.load_sensitivities(sample_sensitivities)
        
        assert len(engine.sensitivities) > 0
        assert engine.sensitivities_df is not None
    
    def test_calculate_risk(self, sample_sensitivities, sample_shocks):
        """Test risk calculation."""
        engine = PortfolioEngine()
        engine.load_sensitivities(sample_sensitivities)
        engine.calculate_risk(sample_shocks, holding_period=10, confidence_level=0.999)
        
        assert len(engine.risk_results) > 0
        
        # Check that PV changes are calculated
        for result in engine.risk_results:
            assert result.pv_change is not None
            assert result.shock_bp > 0
    
    def test_get_risk_summary(self, sample_sensitivities, sample_shocks):
        """Test risk summary generation."""
        engine = PortfolioEngine()
        engine.load_sensitivities(sample_sensitivities)
        engine.calculate_risk(sample_shocks)
        
        summary = engine.get_risk_summary()
        
        assert len(summary) > 0
        assert 'Portfolio_ID' in summary.columns
        assert 'PV_Change' in summary.columns
        
        # Should include TOTAL rows
        assert (summary['Tenor'] == 'TOTAL').any()
    
    def test_get_portfolio_totals(self, sample_sensitivities, sample_shocks):
        """Test portfolio totals calculation."""
        engine = PortfolioEngine()
        engine.load_sensitivities(sample_sensitivities)
        engine.calculate_risk(sample_shocks)
        
        totals = engine.get_portfolio_totals()
        
        assert len(totals) > 0
        assert 'Total_PV_Change' in totals.columns
    
    def test_backtest(self, sample_sensitivities, sample_shocks, tmp_path):
        """Test backtesting functionality."""
        # Create actual PV changes file
        actual_data = []
        for i in range(1, 4):
            for tenor in ['1M', '3M', '6M', '12M']:
                actual_data.append({
                    'PORTFOLIO_ID': f'PORTFOLIO_{i:03d}',
                    'TENOR': tenor,
                    'ACTUAL_PV_CHANGE': np.random.uniform(-10000, 10000)
                })
        
        actual_df = pd.DataFrame(actual_data)
        actual_file = tmp_path / "actual_pv.csv"
        actual_df.to_csv(actual_file, index=False)
        
        engine = PortfolioEngine()
        engine.load_sensitivities(sample_sensitivities)
        engine.calculate_risk(sample_shocks)
        engine.backtest(actual_df)
        
        assert len(engine.backtest_results) > 0
        
        for bt in engine.backtest_results:
            assert bt.absolute_error >= 0
            assert bt.relative_error_pct >= 0
    
    def test_scenario_export(self, sample_sensitivities, sample_shocks, tmp_path):
        """Test scenario export."""
        engine = PortfolioEngine()
        engine.load_sensitivities(sample_sensitivities)
        engine.calculate_risk(sample_shocks)
        
        export_file = tmp_path / "export_test.csv"
        engine.generate_scenario_export(export_file, format='csv')
        
        assert export_file.exists()
        
        # Verify exported content
        exported = pd.read_csv(export_file)
        assert len(exported) > 0
        assert 'Shock_BP' in exported.columns


class TestIntegration:
    """Integration tests for the full pipeline."""
    
    def test_end_to_end_pipeline(self, tmp_path):
        """Test complete pipeline from data generation to risk calculation."""
        # Generate all mock data
        rates_file = tmp_path / "rates.csv"
        sens_file = tmp_path / "sensitivities.csv"
        
        generate_mock_data(start_date="2023-01-01", end_date="2024-12-31", output_path=rates_file)
        generate_mock_sensitivities(n_portfolios=5, output_path=sens_file)
        
        # Load and process rate data
        loader = DataLoader()
        loader.load_from_csv(rates_file)
        loader.calculate_spreads()
        
        # Calculate analytics
        analytics = AnalyticsEngine()
        analytics.set_spreads_data(loader.get_spreads())
        
        shocks = analytics.get_shock_scenarios(
            holding_period=10,
            confidence_level=0.999,
            tenors=['SPREAD_1M', 'SPREAD_3M', 'SPREAD_6M', 'SPREAD_12M']
        )
        
        # Calculate portfolio risk
        engine = PortfolioEngine()
        engine.load_sensitivities(sens_file)
        engine.calculate_risk(shocks, holding_period=10, confidence_level=0.999)
        
        # Get results
        summary = engine.get_risk_summary()
        totals = engine.get_portfolio_totals()
        
        # Verify results
        assert len(summary) > 0
        assert len(totals) > 0
        assert 'PV_Change' in summary.columns
        assert 'Total_PV_Change' in totals.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
