"""
Risk & Quantile Engine for Tenor Basis Risk Analysis.

This module handles the statistical analysis of spread changes,
including calculation of historical deltas and quantile estimation
for risk scenarios (e.g., 99.9% VaR).
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class QuantileResult:
    """Container for quantile calculation results."""
    tenor: str
    holding_period_days: int
    confidence_level: float
    quantile_value: float
    mean: float
    std_dev: float
    skewness: float
    kurtosis: float
    n_observations: int


class AnalyticsEngine:
    """
    Engine for calculating spread changes and statistical risk metrics.
    
    Computes historical spread deltas over various holding periods and
    estimates quantiles for risk scenario analysis.
    """
    
    DEFAULT_HOLDING_PERIODS = [1, 10, 250]  # 1 day, 10 days (~2 weeks), 250 days (~1 year)
    DEFAULT_CONFIDENCE_LEVELS = [0.95, 0.99, 0.999]
    
    def __init__(self, spreads_data: Optional[pd.DataFrame] = None):
        """
        Initialize the analytics engine.
        
        Args:
            spreads_data: DataFrame with spread time series (Date index, SPREAD_* columns)
        """
        self.spreads_data: Optional[pd.DataFrame] = None
        self.spread_deltas: Dict[int, pd.DataFrame] = {}
        self.quantile_results: Dict[Tuple[str, int, float], QuantileResult] = {}
        
        if spreads_data is not None:
            self.set_spreads_data(spreads_data)
    
    def set_spreads_data(self, spreads_data: pd.DataFrame) -> 'AnalyticsEngine':
        """
        Set the spread time series data.
        
        Args:
            spreads_data: DataFrame with Date column and SPREAD_* columns
            
        Returns:
            Self for method chaining
        """
        self.spreads_data = spreads_data.copy()
        
        # Ensure Date is the index
        if 'Date' in self.spreads_data.columns:
            self.spreads_data = self.spreads_data.set_index('Date')
        
        # Sort by date
        self.spreads_data = self.spreads_data.sort_index()
        
        # Clear cached calculations
        self.spread_deltas.clear()
        self.quantile_results.clear()
        
        return self
    
    def calculate_spread_deltas(self, 
                                 holding_periods: Optional[List[int]] = None) -> 'AnalyticsEngine':
        """
        Calculate historical spread changes (deltas) for specified holding periods.
        
        Args:
            holding_periods: List of holding periods in days (default: [1, 10, 250])
            
        Returns:
            Self for method chaining
        """
        if self.spreads_data is None:
            raise ValueError("No spreads data set. Call set_spreads_data() first.")
        
        if holding_periods is None:
            holding_periods = self.DEFAULT_HOLDING_PERIODS
        
        for period in holding_periods:
            # Calculate lagged differences
            delta_df = self.spreads_data.diff(period)
            
            # Drop NaN values from the beginning
            delta_df = delta_df.dropna()
            
            self.spread_deltas[period] = delta_df
        
        return self
    
    def get_spread_deltas(self, holding_period: int) -> pd.DataFrame:
        """
        Get calculated spread deltas for a specific holding period.
        
        Args:
            holding_period: Holding period in days
            
        Returns:
            DataFrame with spread deltas
        """
        if holding_period not in self.spread_deltas:
            self.calculate_spread_deltas([holding_period])
        
        return self.spread_deltas[holding_period].copy()
    
    def calculate_quantiles(self,
                            holding_period: int = 10,
                            confidence_levels: Optional[List[float]] = None,
                            tenors: Optional[List[str]] = None,
                            method: str = 'historical') -> Dict[Tuple[str, int, float], QuantileResult]:
        """
        Calculate quantiles for spread changes.
        
        Args:
            holding_period: Holding period in days
            confidence_levels: List of confidence levels (default: [0.95, 0.99, 0.999])
            tenors: List of tenors to analyze (default: all available)
            method: Quantile calculation method ('historical' or 'parametric')
            
        Returns:
            Dictionary mapping (tenor, holding_period, confidence_level) to QuantileResult
        """
        if holding_period not in self.spread_deltas:
            self.calculate_spread_deltas([holding_period])
        
        delta_df = self.spread_deltas[holding_period]
        
        if tenors is None:
            tenors = [col for col in delta_df.columns if col.startswith('SPREAD_')]
        
        if confidence_levels is None:
            confidence_levels = self.DEFAULT_CONFIDENCE_LEVELS
        
        results = {}
        
        for tenor in tenors:
            if tenor not in delta_df.columns:
                continue
            
            delta_series = delta_df[tenor].dropna()
            
            if len(delta_series) < 10:
                continue  # Not enough data
            
            for conf_level in confidence_levels:
                key = (tenor, holding_period, conf_level)
                
                if method == 'historical':
                    quantile_value = delta_series.quantile(conf_level)
                elif method == 'parametric':
                    # Fit normal distribution and calculate parametric quantile
                    mean = delta_series.mean()
                    std = delta_series.std()
                    quantile_value = stats.norm.ppf(conf_level, loc=mean, scale=std)
                else:
                    raise ValueError(f"Unknown method: {method}")
                
                result = QuantileResult(
                    tenor=tenor,
                    holding_period_days=holding_period,
                    confidence_level=conf_level,
                    quantile_value=quantile_value,
                    mean=delta_series.mean(),
                    std_dev=delta_series.std(),
                    skewness=float(stats.skew(delta_series)),
                    kurtosis=float(stats.kurtosis(delta_series)),
                    n_observations=len(delta_series)
                )
                
                results[key] = result
                self.quantile_results[key] = result
        
        return results
    
    def get_quantile(self, 
                     tenor: str,
                     holding_period: int,
                     confidence_level: float) -> Optional[QuantileResult]:
        """
        Get a specific quantile result.
        
        Args:
            tenor: Tenor name (e.g., 'SPREAD_6M')
            holding_period: Holding period in days
            confidence_level: Confidence level (e.g., 0.999)
            
        Returns:
            QuantileResult or None if not calculated
        """
        key = (tenor, holding_period, confidence_level)
        return self.quantile_results.get(key)
    
    def get_shock_scenarios(self,
                            holding_period: int = 10,
                            confidence_level: float = 0.999,
                            tenors: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Get shock scenarios (quantile values) for risk calculation.
        
        Args:
            holding_period: Holding period in days
            confidence_level: Confidence level for the shock
            tenors: List of tenors (default: all available)
            
        Returns:
            Dictionary mapping tenor names to shock values (in basis points)
        """
        if (tenor := next(iter(tenors or [])), holding_period, confidence_level) not in self.quantile_results:
            self.calculate_quantiles(holding_period, [confidence_level], tenors)
        
        shocks = {}
        for tenor in (tenors or []):
            key = (tenor, holding_period, confidence_level)
            if key in self.quantile_results:
                # Convert to basis points (multiply by 10000)
                shocks[tenor] = self.quantile_results[key].quantile_value * 10000
        
        return shocks
    
    def get_statistics_summary(self, 
                               holding_period: int = 10) -> pd.DataFrame:
        """
        Get a summary statistics table for all tenors.
        
        Args:
            holding_period: Holding period in days
            
        Returns:
            DataFrame with statistics for each tenor
        """
        if holding_period not in self.spread_deltas:
            self.calculate_spread_deltas([holding_period])
        
        delta_df = self.spread_deltas[holding_period]
        
        summary_data = []
        for col in delta_df.columns:
            series = delta_df[col].dropna()
            if len(series) < 10:
                continue
            
            summary_data.append({
                'Tenor': col,
                'Mean (bp)': series.mean() * 10000,
                'Std Dev (bp)': series.std() * 10000,
                'Min (bp)': series.min() * 10000,
                'Max (bp)': series.max() * 10000,
                'Skewness': float(stats.skew(series)),
                'Kurtosis': float(stats.kurtosis(series)),
                'Observations': len(series)
            })
        
        return pd.DataFrame(summary_data)
    
    def backtest_quantiles(self,
                           holding_period: int = 10,
                           confidence_level: float = 0.999,
                           tenor: Optional[str] = None) -> Dict[str, float]:
        """
        Backtest quantile estimates by checking exceedance frequency.
        
        Args:
            holding_period: Holding period in days
            confidence_level: Expected confidence level
            tenor: Specific tenor to test (default: all)
            
        Returns:
            Dictionary with backtest metrics
        """
        if holding_period not in self.spread_deltas:
            self.calculate_spread_deltas([holding_period])
        
        delta_df = self.spread_deltas[holding_period]
        
        if tenor is None:
            tenors = [col for col in delta_df.columns if col.startswith('SPREAD_')]
        else:
            tenors = [tenor]
        
        results = {}
        for tenor in tenors:
            if tenor not in delta_df.columns:
                continue
            
            delta_series = delta_df[tenor].dropna()
            
            # Calculate the quantile threshold
            threshold = delta_series.quantile(confidence_level)
            
            # Count exceedances
            n_total = len(delta_series)
            n_exceedances = (delta_series > threshold).sum()
            
            # Actual exceedance rate
            actual_rate = n_exceedances / n_total
            expected_rate = 1 - confidence_level
            
            results[tenor] = {
                'threshold_bp': threshold * 10000,
                'n_total': n_total,
                'n_exceedances': n_exceedances,
                'actual_rate': actual_rate,
                'expected_rate': expected_rate,
                'ratio': actual_rate / expected_rate if expected_rate > 0 else float('nan')
            }
        
        return results


if __name__ == "__main__":
    # Example usage with mock data
    from pathlib import Path
    from data_loader import DataLoader, generate_mock_data
    
    # Generate mock data if it doesn't exist
    mock_path = Path(__file__).parent / "data" / "mock_rates.csv"
    if not mock_path.exists():
        generate_mock_data(output_path=mock_path)
    
    # Load data
    loader = DataLoader()
    loader.load_from_csv(mock_path)
    loader.calculate_spreads()
    
    # Initialize analytics engine
    engine = AnalyticsEngine()
    engine.set_spreads_data(loader.get_spreads())
    
    # Calculate spread deltas
    engine.calculate_spread_deltas([1, 10, 250])
    
    # Calculate quantiles
    engine.calculate_quantiles(holding_period=10, confidence_levels=[0.95, 0.99, 0.999])
    
    # Print summary
    print("=" * 60)
    print("SPREAD CHANGE STATISTICS (10-day holding period)")
    print("=" * 60)
    print(engine.get_statistics_summary(holding_period=10).to_string(index=False))
    
    print("\n" + "=" * 60)
    print("99.9% QUANTILE SHOCK SCENARIOS (basis points)")
    print("=" * 60)
    shocks = engine.get_shock_scenarios(holding_period=10, confidence_level=0.999,
                                         tenors=['SPREAD_1M', 'SPREAD_3M', 'SPREAD_6M', 'SPREAD_12M'])
    for tenor, shock in shocks.items():
        print(f"{tenor}: {shock:.2f} bp")
    
    print("\n" + "=" * 60)
    print("QUANTILE BACKTEST RESULTS")
    print("=" * 60)
    backtest = engine.backtest_quantiles(holding_period=10, confidence_level=0.999)
    for tenor, metrics in backtest.items():
        print(f"\n{tenor}:")
        print(f"  Threshold: {metrics['threshold_bp']:.2f} bp")
        print(f"  Exceedances: {metrics['n_exceedances']} / {metrics['n_total']} ({metrics['actual_rate']:.4%})")
        print(f"  Expected: {metrics['expected_rate']:.4%}")
        print(f"  Ratio (actual/expected): {metrics['ratio']:.2f}")
