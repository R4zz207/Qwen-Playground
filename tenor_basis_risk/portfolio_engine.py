"""
Portfolio & Approximation Engine for Tenor Basis Risk Analysis.

This module handles portfolio sensitivities (DV01) import from sDIS+,
matrix-based PV change calculations, and backtesting against historical
revaluation results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field


@dataclass
class PortfolioSensitivity:
    """Container for portfolio sensitivity data."""
    portfolio_id: str
    tenor: str  # e.g., '1M', '3M', '6M', '12M'
    dv01_spread: float  # PV change per 1 BP spread shift
    currency: str = 'EUR'


@dataclass
class RiskResult:
    """Container for risk calculation results."""
    portfolio_id: str
    tenor: str
    dv01: float
    shock_bp: float
    pv_change: float  # Approximated PV change
    holding_period_days: int
    confidence_level: float


@dataclass 
class BacktestResult:
    """Container for backtesting results."""
    portfolio_id: str
    tenor: str
    approximated_pv_change: float
    actual_pv_change: float
    absolute_error: float
    relative_error_pct: float


class PortfolioEngine:
    """
    Engine for portfolio-level risk approximation using the Delta-Grid approach.
    
    Calculates approximated PV changes as:
    ΔPV ≈ DV01_tenor × ΔSpread_quantile × 10,000
    """
    
    def __init__(self):
        self.sensitivities: List[PortfolioSensitivity] = []
        self.sensitivities_df: Optional[pd.DataFrame] = None
        self.risk_results: List[RiskResult] = []
        self.backtest_results: List[BacktestResult] = []
    
    def load_sensitivities(self, file_path: Union[str, Path]) -> 'PortfolioEngine':
        """
        Load portfolio sensitivities from CSV/Excel file (sDIS+ export format).
        
        Expected columns: Portfolio_ID, Tenor, DV01_Spread, Currency (optional)
        
        Args:
            file_path: Path to CSV or Excel file
            
        Returns:
            Self for method chaining
        """
        file_path = Path(file_path)
        
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        # Normalize column names
        df.columns = df.columns.str.strip().str.upper()
        
        # Map common column name variations
        column_mapping = {
            'PORTFOLIO_ID': 'PORTFOLIO_ID',
            'PORTFOLIO': 'PORTFOLIO_ID',
            'TENOR': 'TENOR',
            'DV01_SPREAD': 'DV01_SPREAD',
            'DV01': 'DV01_SPREAD',
            'SENSITIVITY': 'DV01_SPREAD',
            'CURRENCY': 'CURRENCY'
        }
        
        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
        
        # Validate required columns
        required_cols = ['PORTFOLIO_ID', 'TENOR', 'DV01_SPREAD']
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Store as DataFrame
        self.sensitivities_df = df.copy()
        
        # Also store as list of dataclass objects
        self.sensitivities = []
        for _, row in df.iterrows():
            tenor_val = str(row['TENOR']).upper().strip()
            # Keep the 'M' suffix for proper matching with shock scenarios
            if not tenor_val.endswith('M') and tenor_val.isdigit():
                tenor_val = tenor_val + 'M'
            
            sens = PortfolioSensitivity(
                portfolio_id=str(row['PORTFOLIO_ID']),
                tenor=tenor_val,
                dv01_spread=float(row['DV01_SPREAD']),
                currency=row.get('CURRENCY', 'EUR')
            )
            self.sensitivities.append(sens)
        
        return self
    
    def load_sensitivities_from_dict(self, 
                                      sensitivities_data: List[Dict]) -> 'PortfolioEngine':
        """
        Load sensitivities from a list of dictionaries.
        
        Args:
            sensitivities_data: List of dicts with keys: portfolio_id, tenor, dv01_spread
            
        Returns:
            Self for method chaining
        """
        df = pd.DataFrame(sensitivities_data)
        
        # Rename columns to standard format
        df = df.rename(columns={
            'portfolio_id': 'PORTFOLIO_ID',
            'tenor': 'TENOR',
            'dv01_spread': 'DV01_SPREAD'
        })
        
        self.sensitivities_df = df[['PORTFOLIO_ID', 'TENOR', 'DV01_SPREAD']].copy()
        
        self.sensitivities = [
            PortfolioSensitivity(
                portfolio_id=str(row['PORTFOLIO_ID']),
                tenor=str(row['TENOR']),
                dv01_spread=float(row['DV01_SPREAD'])
            )
            for _, row in df.iterrows()
        ]
        
        return self
    
    def calculate_risk(self,
                       shock_scenarios: Dict[str, float],
                       holding_period: int = 10,
                       confidence_level: float = 0.999) -> 'PortfolioEngine':
        """
        Calculate approximated PV changes using the Delta-Grid approach.
        
        Formula: ΔPV ≈ DV01 × Shock_BP
        
        Args:
            shock_scenarios: Dict mapping tenor codes to shock values in BP
                            (e.g., {'SPREAD_6M': 45.2})
            holding_period: Holding period in days
            confidence_level: Confidence level for the scenario
            
        Returns:
            Self for method chaining
        """
        self.risk_results = []
        
        for sens in self.sensitivities:
            # Map tenor to spread column name (handle both '1M' and '1' formats)
            tenor_normalized = sens.tenor.upper().replace('M', '')
            spread_col = f"SPREAD_{tenor_normalized}M" if not tenor_normalized.endswith('M') else f"SPREAD_{sens.tenor.upper()}"
            
            # Try different formats - match SPREAD_1M, SPREAD_3M, etc.
            shock_bp = 0.0
            tenor_upper = sens.tenor.upper()
            for possible_col in [f"SPREAD_{tenor_upper}", f"SPREAD_{tenor_upper.replace('M', '')}",
                                  tenor_upper, tenor_upper.replace('M', '')]:
                if possible_col in shock_scenarios:
                    shock_bp = shock_scenarios[possible_col]
                    break
            
            # Calculate approximated PV change
            # DV01 is typically expressed as PV change per 1 BP
            pv_change = sens.dv01_spread * shock_bp
            
            result = RiskResult(
                portfolio_id=sens.portfolio_id,
                tenor=sens.tenor,
                dv01=sens.dv01_spread,
                shock_bp=shock_bp,
                pv_change=pv_change,
                holding_period_days=holding_period,
                confidence_level=confidence_level
            )
            self.risk_results.append(result)
        
        return self
    
    def get_risk_summary(self) -> pd.DataFrame:
        """
        Get a summary of risk results by portfolio and tenor.
        
        Returns:
            DataFrame with risk metrics
        """
        if not self.risk_results:
            raise ValueError("No risk results calculated. Call calculate_risk() first.")
        
        data = []
        for result in self.risk_results:
            data.append({
                'Portfolio_ID': result.portfolio_id,
                'Tenor': result.tenor,
                'DV01': result.dv01,
                'Shock_BP': result.shock_bp,
                'PV_Change': result.pv_change,
                'Holding_Period_Days': result.holding_period_days,
                'Confidence_Level': result.confidence_level
            })
        
        df = pd.DataFrame(data)
        
        # Add totals by portfolio
        portfolio_totals = df.groupby('Portfolio_ID')['PV_Change'].sum().reset_index()
        portfolio_totals['Tenor'] = 'TOTAL'
        portfolio_totals['DV01'] = None
        portfolio_totals['Shock_BP'] = None
        portfolio_totals['Holding_Period_Days'] = portfolio_totals['Holding_Period_Days'] = portfolio_totals['Holding_Period_Days'] = portfolio_totals['Holding_Period_Days'] = None
        portfolio_totals['Confidence_Level'] = None
        
        # Combine detailed and total rows
        summary = pd.concat([df, portfolio_totals], ignore_index=True)
        
        return summary
    
    def get_portfolio_totals(self) -> pd.DataFrame:
        """
        Get total PV changes by portfolio.
        
        Returns:
            DataFrame with portfolio totals
        """
        if not self.risk_results:
            raise ValueError("No risk results calculated. Call calculate_risk() first.")
        
        data = []
        portfolio_ids = set(r.portfolio_id for r in self.risk_results)
        
        for pid in portfolio_ids:
            portfolio_results = [r for r in self.risk_results if r.portfolio_id == pid]
            total_pv = sum(r.pv_change for r in portfolio_results)
            
            data.append({
                'Portfolio_ID': pid,
                'Total_PV_Change': total_pv,
                'N_Tenors': len(portfolio_results),
                'Max_Single_Tenor_Risk': max(abs(r.pv_change) for r in portfolio_results),
                'Holding_Period_Days': portfolio_results[0].holding_period_days,
                'Confidence_Level': portfolio_results[0].confidence_level
            })
        
        return pd.DataFrame(data)
    
    def load_backtest_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load historical revaluation results from sDIS+ for backtesting.
        
        Expected columns: Portfolio_ID, Tenor, Date, Actual_PV_Change
        
        Args:
            file_path: Path to CSV or Excel file
            
        Returns:
            DataFrame with backtest data
        """
        file_path = Path(file_path)
        
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        # Normalize column names
        df.columns = df.columns.str.strip().str.upper()
        
        return df
    
    def backtest(self,
                 actual_pv_changes: pd.DataFrame,
                 holding_period: int = 10,
                 confidence_level: float = 0.999) -> 'PortfolioEngine':
        """
        Compare approximated PV changes against actual sDIS+ revaluations.
        
        Args:
            actual_pv_changes: DataFrame with columns: Portfolio_ID, Tenor, Actual_PV_Change
            holding_period: Holding period used for the approximation
            confidence_level: Confidence level used for the approximation
            
        Returns:
            Self for method chaining
        """
        self.backtest_results = []
        
        # Normalize column names in actual data
        actual_df = actual_pv_changes.copy()
        actual_df.columns = actual_df.columns.str.strip().str.upper()
        
        # Create lookup for actual values - normalize tenor format
        actual_lookup = {}
        for _, row in actual_df.iterrows():
            tenor_val = str(row.get('TENOR', '')).upper().strip()
            # Add 'M' suffix if missing and it's a number
            if not tenor_val.endswith('M') and tenor_val.isdigit():
                tenor_val = tenor_val + 'M'
            key = (str(row.get('PORTFOLIO_ID', '')), tenor_val)
            actual_lookup[key] = float(row.get('ACTUAL_PV_CHANGE', 0))
        
        for result in self.risk_results:
            key = (result.portfolio_id, result.tenor)
            actual_pv = actual_lookup.get(key, None)
            
            if actual_pv is not None:
                abs_error = abs(result.pv_change - actual_pv)
                rel_error = (abs_error / abs(actual_pv) * 100) if actual_pv != 0 else float('inf')
                
                backtest = BacktestResult(
                    portfolio_id=result.portfolio_id,
                    tenor=result.tenor,
                    approximated_pv_change=result.pv_change,
                    actual_pv_change=actual_pv,
                    absolute_error=abs_error,
                    relative_error_pct=rel_error
                )
                self.backtest_results.append(backtest)
        
        return self
    
    def get_backtest_summary(self) -> pd.DataFrame:
        """
        Get summary statistics of backtesting results.
        
        Returns:
            DataFrame with backtest metrics
        """
        if not self.backtest_results:
            raise ValueError("No backtest results. Call backtest() first.")
        
        data = []
        for bt in self.backtest_results:
            data.append({
                'Portfolio_ID': bt.portfolio_id,
                'Tenor': bt.tenor,
                'Approximated': bt.approximated_pv_change,
                'Actual': bt.actual_pv_change,
                'Absolute_Error': bt.absolute_error,
                'Relative_Error_Pct': bt.relative_error_pct
            })
        
        df = pd.DataFrame(data)
        
        # Add aggregate statistics
        stats = {
            'Metric': ['MAE', 'MAPE (%)', 'Max Error', 'Min Error', 'Mean Error'],
            'Value': [
                df['Absolute_Error'].mean(),
                df['Relative_Error_Pct'].mean(),
                df['Absolute_Error'].max(),
                df['Absolute_Error'].min(),
                (df['Approximated'] - df['Actual']).mean()
            ]
        }
        
        return df, pd.DataFrame(stats)
    
    def generate_scenario_export(self,
                                  output_path: Union[str, Path],
                                  format: str = 'csv') -> None:
        """
        Export risk scenarios for potential re-import into sDIS+.
        
        Args:
            output_path: Path for the output file
            format: Output format ('csv' or 'excel')
        """
        if not self.risk_results:
            raise ValueError("No risk results calculated. Call calculate_risk() first.")
        
        output_path = Path(output_path)
        
        # Create export DataFrame
        export_data = []
        for result in self.risk_results:
            export_data.append({
                'Portfolio_ID': result.portfolio_id,
                'Tenor': result.tenor,
                'DV01_Spread': result.dv01,
                'Shock_BP': result.shock_bp,
                'PV_Change_Approximated': result.pv_change,
                'Holding_Period_Days': result.holding_period_days,
                'Confidence_Level': result.confidence_level,
                'Scenario_Type': 'Tenor_Basis_Risk'
            })
        
        export_df = pd.DataFrame(export_data)
        
        if format == 'csv':
            export_df.to_csv(output_path, index=False)
        elif format == 'excel':
            export_df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Scenario export saved to: {output_path}")


def generate_mock_sensitivities(n_portfolios: int = 5,
                                 tenors: List[str] = None,
                                 output_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Generate mock portfolio sensitivities for testing.
    
    Args:
        n_portfolios: Number of portfolios to generate
        tenors: List of tenors (default: ['1M', '3M', '6M', '12M'])
        output_path: Optional path to save as CSV
        
    Returns:
        DataFrame with mock sensitivities
    """
    np.random.seed(42)
    
    if tenors is None:
        tenors = ['1M', '3M', '6M', '12M']
    
    data = []
    for i in range(n_portfolios):
        portfolio_id = f"PORTFOLIO_{i+1:03d}"
        for tenor in tenors:
            # DV01 typically ranges from thousands to millions depending on portfolio size
            dv01 = np.random.uniform(1000, 100000)
            
            data.append({
                'Portfolio_ID': portfolio_id,
                'Tenor': tenor,
                'DV01_Spread': dv01,
                'Currency': 'EUR'
            })
    
    df = pd.DataFrame(data)
    
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Mock sensitivities saved to {output_path}")
    
    return df


if __name__ == "__main__":
    # Example usage with mock data
    from pathlib import Path
    from analytics import AnalyticsEngine
    from data_loader import DataLoader, generate_mock_data
    
    # Setup paths
    data_dir = Path(__file__).parent / "data"
    rates_path = data_dir / "mock_rates.csv"
    sensitivities_path = data_dir / "mock_sensitivities.csv"
    
    # Generate mock data if needed
    if not rates_path.exists():
        generate_mock_data(output_path=rates_path)
    if not sensitivities_path.exists():
        generate_mock_sensitivities(output_path=sensitivities_path)
    
    # Load rate data and calculate shocks
    loader = DataLoader()
    loader.load_from_csv(rates_path)
    loader.calculate_spreads()
    
    analytics = AnalyticsEngine()
    analytics.set_spreads_data(loader.get_spreads())
    analytics.calculate_quantiles(holding_period=10, confidence_levels=[0.999])
    
    # Get shock scenarios
    shocks = analytics.get_shock_scenarios(
        holding_period=10,
        confidence_level=0.999,
        tenors=['SPREAD_1M', 'SPREAD_3M', 'SPREAD_6M', 'SPREAD_12M']
    )
    
    print("=" * 60)
    print("SHOCK SCENARIOS (99.9% Quantile, 10-day holding period)")
    print("=" * 60)
    for tenor, shock in shocks.items():
        print(f"{tenor}: {shock:.2f} bp")
    
    # Load portfolio sensitivities
    engine = PortfolioEngine()
    engine.load_sensitivities(sensitivities_path)
    
    print("\n" + "=" * 60)
    print("LOADED SENSITIVITIES")
    print("=" * 60)
    print(f"Total positions: {len(engine.sensitivities)}")
    print(engine.sensitivities_df.to_string(index=False))
    
    # Calculate risk
    engine.calculate_risk(shocks, holding_period=10, confidence_level=0.999)
    
    print("\n" + "=" * 60)
    print("RISK RESULTS")
    print("=" * 60)
    risk_summary = engine.get_risk_summary()
    print(risk_summary.to_string(index=False))
    
    print("\n" + "=" * 60)
    print("PORTFOLIO TOTALS")
    print("=" * 60)
    totals = engine.get_portfolio_totals()
    print(totals.to_string(index=False))
    
    # Export scenarios
    export_path = data_dir / "scenario_export.csv"
    engine.generate_scenario_export(export_path, format='csv')
