"""
Data Ingestion Engine for Tenor Basis Risk Analysis.

This module handles the import and preprocessing of interest rate time series data
(Euribor 1M, 3M, 6M, 12M and €STR) from various sources (CSV, Excel, API).
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Union
from abc import ABC, abstractmethod


class DataSource(ABC):
    """Abstract base class for data sources."""
    
    @abstractmethod
    def load_data(self) -> pd.DataFrame:
        """Load raw interest rate data."""
        pass


class CSVDataSource(DataSource):
    """CSV file data source."""
    
    def __init__(self, file_path: Union[str, Path]):
        self.file_path = Path(file_path)
    
    def load_data(self) -> pd.DataFrame:
        """Load data from CSV file."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.file_path}")
        
        df = pd.read_csv(self.file_path, parse_dates=['Date'])
        return df


class ExcelDataSource(DataSource):
    """Excel file data source."""
    
    def __init__(self, file_path: Union[str, Path], sheet_name: Optional[str] = None):
        self.file_path = Path(file_path)
        self.sheet_name = sheet_name
    
    def load_data(self) -> pd.DataFrame:
        """Load data from Excel file."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"Excel file not found: {self.file_path}")
        
        df = pd.read_excel(self.file_path, sheet_name=self.sheet_name, parse_dates=['Date'])
        return df


class DataLoader:
    """
    Main data loader class for interest rate time series.
    
    Handles loading, cleaning, and preprocessing of Euribor and €STR data,
    including spread calculation between tenors.
    """
    
    REQUIRED_COLUMNS = ['Date', 'EURIBOR_1M', 'EURIBOR_3M', 'EURIBOR_6M', 
                        'EURIBOR_12M', 'ESTR']
    TENOR_COLUMNS = ['EURIBOR_1M', 'EURIBOR_3M', 'EURIBOR_6M', 'EURIBOR_12M']
    
    def __init__(self):
        self.data: Optional[pd.DataFrame] = None
        self.spreads: Optional[pd.DataFrame] = None
    
    def load(self, source: DataSource) -> 'DataLoader':
        """
        Load data from a data source.
        
        Args:
            source: DataSource instance (CSV or Excel)
            
        Returns:
            Self for method chaining
        """
        self.data = source.load_data()
        self._validate_columns()
        self._clean_data()
        return self
    
    def load_from_csv(self, file_path: Union[str, Path]) -> 'DataLoader':
        """Convenience method to load from CSV."""
        return self.load(CSVDataSource(file_path))
    
    def load_from_excel(self, file_path: Union[str, Path], 
                        sheet_name: Optional[str] = None) -> 'DataLoader':
        """Convenience method to load from Excel."""
        return self.load(ExcelDataSource(file_path, sheet_name))
    
    def _validate_columns(self) -> None:
        """Validate that required columns are present."""
        if self.data is None:
            raise ValueError("No data loaded")
        
        missing_cols = set(self.REQUIRED_COLUMNS) - set(self.data.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
    def _clean_data(self) -> None:
        """
        Clean the data: handle missing values, sort by date, remove duplicates.
        """
        if self.data is None:
            return
        
        # Sort by date
        self.data = self.data.sort_values('Date').reset_index(drop=True)
        
        # Remove duplicates based on date
        self.data = self.data.drop_duplicates(subset=['Date'], keep='last')
        
        # Forward fill missing values (rates typically don't have gaps)
        self.data = self.data.ffill()
        
        # Drop any remaining rows with NaN
        self.data = self.data.dropna()
    
    def calculate_spreads(self) -> 'DataLoader':
        """
        Calculate spreads between Euribor tenors and €STR.
        
        Spread = Euribor_tenor - €STR
        
        Returns:
            Self for method chaining
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load() first.")
        
        self.spreads = self.data[['Date']].copy()
        
        for tenor in self.TENOR_COLUMNS:
            spread_col = f"SPREAD_{tenor.split('_')[1]}"
            self.spreads[spread_col] = self.data[tenor] - self.data['ESTR']
        
        return self
    
    def get_data(self) -> pd.DataFrame:
        """Get the raw interest rate data."""
        if self.data is None:
            raise ValueError("No data loaded")
        return self.data.copy()
    
    def get_spreads(self) -> pd.DataFrame:
        """Get the calculated spreads."""
        if self.spreads is None:
            raise ValueError("Spreads not calculated. Call calculate_spreads() first.")
        return self.spreads.copy()
    
    def get_tenor_series(self, tenor: str) -> pd.Series:
        """
        Get a specific tenor time series.
        
        Args:
            tenor: Tenor name (e.g., 'EURIBOR_6M', 'ESTR')
            
        Returns:
            Time series for the specified tenor
        """
        if self.data is None:
            raise ValueError("No data loaded")
        
        if tenor not in self.data.columns:
            raise ValueError(f"Unknown tenor: {tenor}")
        
        return self.data.set_index('Date')[tenor]
    
    def get_spread_series(self, tenor_code: str) -> pd.Series:
        """
        Get spread series for a specific tenor.
        
        Args:
            tenor_code: Tenor code (e.g., '1M', '3M', '6M', '12M')
            
        Returns:
            Spread time series for the specified tenor
        """
        if self.spreads is None:
            raise ValueError("Spreads not calculated. Call calculate_spreads() first.")
        
        spread_col = f"SPREAD_{tenor_code}"
        if spread_col not in self.spreads.columns:
            raise ValueError(f"Unknown spread column: {spread_col}")
        
        return self.spreads.set_index('Date')[spread_col]


def generate_mock_data(start_date: str = "2020-01-01", 
                       end_date: str = "2024-12-31",
                       output_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Generate mock interest rate data for testing purposes.
    
    Args:
        start_date: Start date for the time series
        end_date: End date for the time series
        output_path: Optional path to save the generated data as CSV
        
    Returns:
        DataFrame with mock interest rate data
    """
    import numpy as np
    
    np.random.seed(42)
    
    # Generate date range (business days only)
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    n_days = len(dates)
    
    # Generate €STR (base rate)
    estr = np.cumsum(np.random.randn(n_days) * 0.0001) + 0.0
    estr = np.clip(estr, -0.005, 0.04)  # Keep in realistic range
    
    # Generate Euribor spreads over €STR (with typical term structure)
    spread_1m = np.cumsum(np.random.randn(n_days) * 0.00005) + 0.0005
    spread_3m = np.cumsum(np.random.randn(n_days) * 0.00008) + 0.0015
    spread_6m = np.cumsum(np.random.randn(n_days) * 0.0001) + 0.0025
    spread_12m = np.cumsum(np.random.randn(n_days) * 0.00012) + 0.0035
    
    # Clip spreads to realistic ranges
    spread_1m = np.clip(spread_1m, 0.0001, 0.002)
    spread_3m = np.clip(spread_3m, 0.0005, 0.003)
    spread_6m = np.clip(spread_6m, 0.001, 0.004)
    spread_12m = np.clip(spread_12m, 0.0015, 0.005)
    
    # Calculate Euribor rates
    euribor_1m = estr + spread_1m
    euribor_3m = estr + spread_3m
    euribor_6m = estr + spread_6m
    euribor_12m = estr + spread_12m
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'EURIBOR_1M': euribor_1m,
        'EURIBOR_3M': euribor_3m,
        'EURIBOR_6M': euribor_6m,
        'EURIBOR_12M': euribor_12m,
        'ESTR': estr
    })
    
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Mock data saved to {output_path}")
    
    return df


if __name__ == "__main__":
    # Example usage with mock data
    mock_path = Path(__file__).parent / "data" / "mock_rates.csv"
    generate_mock_data(output_path=mock_path)
    
    # Load and process data
    loader = DataLoader()
    loader.load_from_csv(mock_path)
    loader.calculate_spreads()
    
    print("Loaded data shape:", loader.get_data().shape)
    print("\nSpread statistics:")
    print(loader.get_spreads().describe())
