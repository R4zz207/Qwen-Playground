"""
Tenor Basis Risk Analysis Application

A modular Python application for approximating tenor basis risk
using a Delta-Grid approach instead of full revaluation.

Usage:
    # Run the Streamlit dashboard
    streamlit run app.py
    
    # Run tests
    pytest tests/
    
    # Generate mock data manually
    python -c "from data_loader import generate_mock_data; generate_mock_data(output_path='data/rates.csv')"
"""

__version__ = "1.0.0"
__author__ = "Quantitative Developer"
