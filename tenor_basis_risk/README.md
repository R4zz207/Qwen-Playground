# Tenor Basis Risk Analysis Application

A modular Python application for approximating **Tenor Basis Risk** of bank portfolios using a high-performance sensitivity model, replacing the time-consuming full revaluation process in sDIS+.

## Overview

This application implements a **Delta-Grid approach** for approximate risk calculation:

$$\Delta \text{PV} \approx \text{DV01}_{\text{Tenor}} \times \Delta \text{Spread}_{99.9\%} \times 10.000$$

Instead of performing complete revaluations in sDIS+ for each quantile, we:
1. Import tenor sensitivities (Basis-DV01) once from sDIS+
2. Calculate statistical quantiles from historical spread time series
3. Approximate PV changes as the product of sensitivity and spread shock

## Architecture

```
tenor_basis_risk/
├── data_loader.py       # Data ingestion (CSV, Excel, API)
├── analytics.py         # Risk & quantile calculations
├── portfolio_engine.py  # Portfolio risk approximation
├── app.py               # Streamlit dashboard
├── tests/
│   └── test_tenor_basis_risk.py
└── data/                # Data storage
```

### Modules

| Module | Description |
|--------|-------------|
| `data_loader.py` | Automated import of interest rate time series (Euribor 1M/3M/6M/12M, €STR). Supports CSV/Excel upload and mock data generation. |
| `analytics.py` | Calculates historical spread changes and statistical quantiles (95%, 99%, 99.9%) for configurable holding periods. |
| `portfolio_engine.py` | Imports portfolio sensitivities from sDIS+, calculates matrix-based PV changes, supports backtesting against actual revaluations. |
| `app.py` | Interactive Streamlit dashboard with visualizations and export functionality. |

## Installation

```bash
pip install pandas numpy scipy streamlit plotly pytest openpyxl
```

## Quick Start

### 1. Run the Dashboard

```bash
cd tenor_basis_risk
streamlit run app.py
```

The dashboard will open in your browser with:
- Mock data pre-loaded for demonstration
- Interactive configuration of holding periods and confidence levels
- Visualizations of spread history and distributions
- Portfolio risk calculations and exports

### 2. Using Your Own Data

#### Interest Rate Data
Create a CSV file with columns:
```csv
Date,EURIBOR_1M,EURIBOR_3M,EURIBOR_6M,EURIBOR_12M,ESTR
2024-01-02,0.0385,0.0395,0.0405,0.0420,0.0375
...
```

#### Sensitivity Data (sDIS+ Export)
Create a CSV file with columns:
```csv
Portfolio_ID,Tenor,DV01_Spread,Currency
PORTFOLIO_001,1M,5000,EUR
PORTFOLIO_001,3M,7500,EUR
PORTFOLIO_001,6M,10000,EUR
PORTFOLIO_001,12M,12000,EUR
```

Upload these files via the dashboard sidebar.

## Methodology

### Delta-Grid Approximation

The core formula is:

```
ΔPV ≈ DV01 × ΔSpread_quantile × 10,000
```

Where:
- **DV01**: Present value change per 1 basis point spread shift (from sDIS+)
- **ΔSpread_quantile**: Historical 99.9% quantile of spread changes over the holding period
- **10,000**: Conversion factor from decimal to basis points

### Holding Periods

Configurable holding periods for different risk horizons:
- **1 day**: Short-term trading risk
- **10 days**: Standard regulatory horizon (~2 weeks)
- **250 days**: Long-term strategic risk (~1 year)

### Confidence Levels

Supported confidence levels for quantile calculation:
- **95%**: Moderate stress scenario
- **99%**: Severe stress scenario  
- **99.9%**: Extreme stress scenario (regulatory standard)

## Features

### Data Processing
- ✅ CSV and Excel import
- ✅ Automatic spread calculation (Euribor - €STR)
- ✅ Holiday handling and data cleaning
- ✅ Mock data generation for testing

### Analytics
- ✅ Historical spread delta calculation
- ✅ Multiple quantile methods (historical, parametric)
- ✅ Statistical summary (mean, std, skewness, kurtosis)
- ✅ Quantile backtesting (exceedance analysis)

### Portfolio Engine
- ✅ Matrix-based risk calculation
- ✅ Multi-portfolio support
- ✅ Backtesting against sDIS+ revaluations
- ✅ Scenario export for re-import

### Dashboard
- ✅ Interactive parameter selection
- ✅ Time series visualization (Plotly)
- ✅ Distribution charts with quantile highlighting
- ✅ Risk waterfall charts
- ✅ CSV/Excel export

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Tests cover:
- Data loading and validation
- Spread calculation
- Quantile estimation
- Risk calculation
- End-to-end pipeline

## Example Usage (Python API)

```python
from data_loader import DataLoader, generate_mock_data
from analytics import AnalyticsEngine
from portfolio_engine import PortfolioEngine

# Generate/load data
generate_mock_data(output_path="data/rates.csv")

loader = DataLoader()
loader.load_from_csv("data/rates.csv")
loader.calculate_spreads()

# Calculate shocks
analytics = AnalyticsEngine()
analytics.set_spreads_data(loader.get_spreads())

shocks = analytics.get_shock_scenarios(
    holding_period=10,
    confidence_level=0.999,
    tenors=['SPREAD_1M', 'SPREAD_3M', 'SPREAD_6M', 'SPREAD_12M']
)

# Calculate portfolio risk
engine = PortfolioEngine()
engine.load_sensitivities("data/sensitivities.csv")
engine.calculate_risk(shocks, holding_period=10, confidence_level=0.999)

# Get results
summary = engine.get_risk_summary()
totals = engine.get_portfolio_totals()

print(summary)
print(totals)
```

## Export Format

Generated scenario files include:

| Column | Description |
|--------|-------------|
| Portfolio_ID | Portfolio identifier |
| Tenor | Tenor code (1M, 3M, 6M, 12M) |
| DV01_Spread | Sensitivity from sDIS+ |
| Shock_BP | Calculated 99.9% shock in basis points |
| PV_Change_Approximated | Approximated PV change |
| Holding_Period_Days | Configured holding period |
| Confidence_Level | Configured confidence level |
| Scenario_Type | "Tenor_Basis_Risk" |

## Performance Considerations

- **Vectorized Operations**: All calculations use NumPy/Pandas vectorization
- **Caching**: Analytics results are cached to avoid recalculation
- **Scalability**: Supports hundreds of portfolios simultaneously
- **Memory Efficient**: Processes large time series without loading entire datasets

## Future Enhancements

- [ ] API integration (Deutsche Bundesbank, ECB Data Portal)
- [ ] Correlation-aware multivariate scenarios
- [ ] Monte Carlo simulation option
- [ ] Database backend for persistent storage
- [ ] PDF report generation
- [ ] Real-time data updates

## License

Internal use only - Bank proprietary software.

## Contact

For questions or enhancements, contact the Quantitative Development team.
