"""
Streamlit Dashboard for Tenor Basis Risk Analysis.

Interactive dashboard for visualizing spread time series, quantile analysis,
and portfolio risk calculations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from typing import Optional

# Import local modules
from data_loader import DataLoader, generate_mock_data
from analytics import AnalyticsEngine
from portfolio_engine import PortfolioEngine, generate_mock_sensitivities


def setup_page():
    """Configure the Streamlit page."""
    st.set_page_config(
        page_title="Tenor Basis Risk Analyzer",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            margin-bottom: 1rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 0.5rem;
            text-align: center;
        }
        </style>
    """, unsafe_allow_html=True)


def render_sidebar() -> dict:
    """Render sidebar with configuration options."""
    st.sidebar.header("⚙️ Configuration")
    
    config = {}
    
    # Data source selection
    st.sidebar.subheader("Data Source")
    config['data_source'] = st.sidebar.radio(
        "Interest Rate Data",
        ["Mock Data", "Upload CSV/Excel"],
        index=0
    )
    
    if config['data_source'] == "Upload CSV/Excel":
        uploaded_file = st.sidebar.file_uploader(
            "Upload rate data file",
            type=['csv', 'xlsx'],
            help="Expected columns: Date, EURIBOR_1M, EURIBOR_3M, EURIBOR_6M, EURIBOR_12M, ESTR"
        )
        config['uploaded_file'] = uploaded_file
    
    # Sensitivity data
    st.sidebar.subheader("Portfolio Sensitivities")
    config['sens_source'] = st.sidebar.radio(
        "Sensitivity Data",
        ["Mock Data", "Upload CSV/Excel"],
        index=0
    )
    
    if config['sens_source'] == "Upload CSV/Excel":
        sens_file = st.sidebar.file_uploader(
            "Upload sensitivities file",
            type=['csv', 'xlsx'],
            help="Expected columns: Portfolio_ID, Tenor, DV01_Spread"
        )
        config['sens_file'] = sens_file
    
    # Risk parameters
    st.sidebar.subheader("Risk Parameters")
    config['holding_period'] = st.sidebar.selectbox(
        "Holding Period (days)",
        [1, 5, 10, 20, 250],
        index=2,
        help="Time horizon for spread change calculation"
    )
    
    config['confidence_level'] = st.sidebar.selectbox(
        "Confidence Level",
        [0.95, 0.99, 0.999],
        index=2,
        format_func=lambda x: f"{x*100:.1f}%"
    )
    
    # Tenor selection
    st.sidebar.subheader("Tenor Selection")
    config['selected_tenors'] = st.sidebar.multiselect(
        "Select Tenors",
        ['1M', '3M', '6M', '12M'],
        default=['1M', '3M', '6M', '12M']
    )
    
    return config


def create_spread_chart(loader: DataLoader, selected_tenors: list) -> go.Figure:
    """Create interactive spread time series chart."""
    spreads = loader.get_spreads()
    
    fig = go.Figure()
    
    colors = {'1M': '#1f77b4', '3M': '#ff7f0e', '6M': '#2ca02c', '12M': '#d62728'}
    
    for tenor in selected_tenors:
        col = f'SPREAD_{tenor}'
        if col in spreads.columns:
            fig.add_trace(go.Scatter(
                x=spreads['Date'],
                y=spreads[col] * 10000,  # Convert to basis points
                mode='lines',
                name=f'{tenor} Spread',
                line=dict(color=colors.get(tenor, None)),
                hovertemplate='<b>%{x}</b><br>Spread: %{y:.2f} bp<extra></extra>'
            ))
    
    fig.update_layout(
        title="Historical Spread Development (vs €STR)",
        xaxis_title="Date",
        yaxis_title="Spread (basis points)",
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template='plotly_white'
    )
    
    return fig


def create_distribution_chart(analytics: AnalyticsEngine, 
                               tenor: str,
                               holding_period: int,
                               confidence_level: float) -> go.Figure:
    """Create distribution chart with quantile highlighting."""
    deltas = analytics.get_spread_deltas(holding_period)
    
    col = f'SPREAD_{tenor}'
    if col not in deltas.columns:
        return go.Figure()
    
    delta_series = deltas[col].dropna() * 10000  # Convert to BP
    
    # Calculate quantile
    quantile_value = delta_series.quantile(confidence_level)
    
    fig = go.Figure()
    
    # Histogram
    fig.add_trace(go.Histogram(
        x=delta_series,
        nbinsx=50,
        name='Distribution',
        marker_color='lightblue',
        opacity=0.7
    ))
    
    # Quantile line
    fig.add_vline(
        x=quantile_value,
        line_dash="dash",
        line_color="red",
        line_width=3,
        annotation_text=f"{confidence_level*100:.1f}% Quantile: {quantile_value:.2f} bp",
        annotation_position="top"
    )
    
    # Mean line
    mean_value = delta_series.mean()
    fig.add_vline(
        x=mean_value,
        line_dash="dot",
        line_color="green",
        line_width=2,
        annotation_text=f"Mean: {mean_value:.2f} bp",
        annotation_position="bottom"
    )
    
    fig.update_layout(
        title=f"Distribution of {holding_period}-day Spread Changes ({tenor})",
        xaxis_title="Spread Change (basis points)",
        yaxis_title="Frequency",
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def create_risk_waterfall(risk_summary: pd.DataFrame) -> go.Figure:
    """Create waterfall chart of risk contributions."""
    # Filter out TOTAL rows
    detail_rows = risk_summary[risk_summary['Tenor'] != 'TOTAL'].copy()
    
    # Sort by absolute PV change
    detail_rows = detail_rows.sort_values('PV_Change', key=abs, ascending=False)
    
    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative"] * len(detail_rows),
        x=detail_rows['Portfolio_ID'] + " (" + detail_rows['Tenor'] + ")",
        textposition="outside",
        text=[f"{v:.0f}" for v in detail_rows['PV_Change']],
        y=detail_rows['PV_Change'],
        connector={"line": {"color": "gray"}},
        decreasing={"marker": {"color": "#d62728"}},
        increasing={"marker": {"color": "#2ca02c"}},
    ))
    
    fig.update_layout(
        title="Risk Contribution Waterfall",
        showlegend=False,
        yaxis_title="PV Change",
        template='plotly_white'
    )
    
    return fig


def render_main_dashboard():
    """Render the main dashboard content."""
    st.markdown('<p class="main-header">📊 Tenor Basis Risk Analyzer</p>', unsafe_allow_html=True)
    st.markdown("""
        This application approximates **Tenor Basis Risk** using a Delta-Grid approach:
        
        **ΔPV ≈ DV01 × ΔSpread_Quantile × 10,000**
        
        Instead of full revaluation in sDIS+, we use pre-calculated sensitivities and statistical 
        quantiles from historical spread changes.
    """)
    
    # Render sidebar and get configuration
    config = render_sidebar()
    
    # Initialize session state
    if 'loader' not in st.session_state:
        st.session_state.loader = None
    if 'analytics' not in st.session_state:
        st.session_state.analytics = None
    if 'portfolio_engine' not in st.session_state:
        st.session_state.portfolio_engine = None
    if 'shocks' not in st.session_state:
        st.session_state.shocks = None
    
    # Load data based on configuration
    try:
        # Load interest rate data
        if config['data_source'] == "Mock Data":
            with st.spinner("Generating mock interest rate data..."):
                data_dir = Path(__file__).parent / "data"
                data_dir.mkdir(exist_ok=True)
                rates_path = data_dir / "mock_rates.csv"
                
                if not rates_path.exists():
                    generate_mock_data(output_path=rates_path)
                
                loader = DataLoader()
                loader.load_from_csv(rates_path)
                loader.calculate_spreads()
                st.session_state.loader = loader
                
        else:
            if config.get('uploaded_file') is not None:
                with st.spinner("Loading uploaded data..."):
                    # Save uploaded file temporarily
                    temp_path = Path("/tmp/uploaded_rates.csv")
                    with open(temp_path, "wb") as f:
                        f.write(config['uploaded_file'].getbuffer())
                    
                    loader = DataLoader()
                    loader.load_from_csv(temp_path)
                    loader.calculate_spreads()
                    st.session_state.loader = loader
        
        # Load sensitivity data
        if config['sens_source'] == "Mock Data":
            with st.spinner("Generating mock sensitivities..."):
                data_dir = Path(__file__).parent / "data"
                sens_path = data_dir / "mock_sensitivities.csv"
                
                if not sens_path.exists():
                    generate_mock_sensitivities(output_path=sens_path)
                
                engine = PortfolioEngine()
                engine.load_sensitivities(sens_path)
                st.session_state.portfolio_engine = engine
                
        else:
            if config.get('sens_file') is not None:
                with st.spinner("Loading sensitivities..."):
                    temp_path = Path("/tmp/uploaded_sens.csv")
                    with open(temp_path, "wb") as f:
                        f.write(config['sens_file'].getbuffer())
                    
                    engine = PortfolioEngine()
                    engine.load_sensitivities(temp_path)
                    st.session_state.portfolio_engine = engine
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return
    
    # Check if data is loaded
    if st.session_state.loader is None:
        st.warning("Please upload or generate interest rate data.")
        return
    
    loader = st.session_state.loader
    
    # Tabbed interface
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Spread Analysis",
        "📊 Quantile Analysis", 
        "💼 Portfolio Risk",
        "📋 Export"
    ])
    
    with tab1:
        st.header("Historical Spread Analysis")
        
        if len(config['selected_tenors']) > 0:
            # Display spread chart
            spread_fig = create_spread_chart(loader, config['selected_tenors'])
            st.plotly_chart(spread_fig, use_container_width=True)
            
            # Show statistics table
            st.subheader("Spread Statistics")
            spreads = loader.get_spreads()
            
            stats_data = []
            for tenor in config['selected_tenors']:
                col = f'SPREAD_{tenor}'
                if col in spreads.columns:
                    series = spreads[col]
                    stats_data.append({
                        'Tenor': tenor,
                        'Mean (bp)': series.mean() * 10000,
                        'Std Dev (bp)': series.std() * 10000,
                        'Min (bp)': series.min() * 10000,
                        'Max (bp)': series.max() * 10000,
                        'Current (bp)': series.iloc[-1] * 10000
                    })
            
            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df.style.format("{:.2f}"), use_container_width=True)
        
        # Show raw data option
        with st.expander("View Raw Rate Data"):
            st.dataframe(loader.get_data().tail(100), use_container_width=True)
    
    with tab2:
        st.header("Quantile Analysis")
        
        if st.session_state.analytics is None:
            analytics = AnalyticsEngine()
            analytics.set_spreads_data(loader.get_spreads())
            analytics.calculate_spread_deltas([config['holding_period']])
            analytics.calculate_quantiles(
                holding_period=config['holding_period'],
                confidence_levels=[config['confidence_level']]
            )
            st.session_state.analytics = analytics
            st.session_state.shocks = analytics.get_shock_scenarios(
                holding_period=config['holding_period'],
                confidence_level=config['confidence_level'],
                tenors=[f'SPREAD_{t}' for t in config['selected_tenors']]
            )
        
        analytics = st.session_state.analytics
        
        # Display distribution charts for each tenor
        if len(config['selected_tenors']) > 0:
            cols = st.columns(min(2, len(config['selected_tenors'])))
            
            for idx, tenor in enumerate(config['selected_tenors']):
                dist_fig = create_distribution_chart(
                    analytics, 
                    tenor,
                    config['holding_period'],
                    config['confidence_level']
                )
                with cols[idx % len(cols)]:
                    st.plotly_chart(dist_fig, use_container_width=True)
        
        # Show shock scenarios
        st.subheader(f"Shock Scenarios ({config['confidence_level']*100:.1f}% Quantile, {config['holding_period']}-day)")
        
        if st.session_state.shocks:
            shock_cols = st.columns(len(st.session_state.shocks))
            for idx, (tenor, shock) in enumerate(st.session_state.shocks.items()):
                with shock_cols[idx]:
                    st.metric(
                        label=tenor.replace('SPREAD_', ''),
                        value=f"{shock:.2f} bp",
                        help=f"{config['confidence_level']*100:.1f}% worst-case spread change over {config['holding_period']} days"
                    )
        
        # Statistics summary
        st.subheader("Spread Change Statistics")
        stats_summary = analytics.get_statistics_summary(config['holding_period'])
        st.dataframe(stats_summary, use_container_width=True)
    
    with tab3:
        st.header("Portfolio Risk Calculation")
        
        if st.session_state.portfolio_engine is None:
            st.warning("Please load portfolio sensitivities.")
        else:
            engine = st.session_state.portfolio_engine
            
            # Recalculate risk with current parameters
            if st.session_state.shocks:
                engine.calculate_risk(
                    st.session_state.shocks,
                    holding_period=config['holding_period'],
                    confidence_level=config['confidence_level']
                )
            
            # Display risk summary
            st.subheader("Risk Results by Portfolio")
            risk_summary = engine.get_risk_summary()
            
            # Format and display
            display_df = risk_summary.copy()
            display_df['DV01'] = display_df['DV01'].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "")
            display_df['Shock_BP'] = display_df['Shock_BP'].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "")
            display_df['PV_Change'] = display_df['PV_Change'].apply(lambda x: f"{x:,.0f}")
            
            st.dataframe(display_df, use_container_width=True)
            
            # Portfolio totals
            st.subheader("Portfolio Totals")
            totals = engine.get_portfolio_totals()
            
            # Create metrics for top portfolios
            if len(totals) > 0:
                total_cols = st.columns(min(3, len(totals)))
                for idx, (_, row) in enumerate(totals.iterrows()):
                    with total_cols[idx % len(total_cols)]:
                        st.metric(
                            label=row['Portfolio_ID'],
                            value=f"{row['Total_PV_Change']:,.0f}",
                            help=f"Max single tenor risk: {row['Max_Single_Tenor_Risk']:,.0f}"
                        )
            
            # Waterfall chart
            if len(risk_summary[risk_summary['Tenor'] != 'TOTAL']) > 0:
                st.subheader("Risk Contribution Visualization")
                waterfall_fig = create_risk_waterfall(risk_summary)
                st.plotly_chart(waterfall_fig, use_container_width=True)
    
    with tab4:
        st.header("Export & Reporting")
        
        if st.session_state.portfolio_engine and st.session_state.shocks:
            engine = st.session_state.portfolio_engine
            
            st.subheader("Scenario Export")
            st.markdown("Export calculated scenarios for potential re-import into sDIS+ or further analysis.")
            
            export_format = st.selectbox("Export Format", ["CSV", "Excel"])
            
            if st.button("Generate Export"):
                data_dir = Path(__file__).parent / "data" / "exports"
                data_dir.mkdir(parents=True, exist_ok=True)
                
                timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
                filename = f"tenor_basis_scenarios_{timestamp}"
                
                if export_format == "CSV":
                    filepath = data_dir / f"{filename}.csv"
                    engine.generate_scenario_export(filepath, format='csv')
                else:
                    filepath = data_dir / f"{filename}.xlsx"
                    engine.generate_scenario_export(filepath, format='excel')
                
                with open(filepath, "rb") as f:
                    st.download_button(
                        label="Download Export",
                        data=f.read(),
                        file_name=filepath.name,
                        mime="text/csv" if export_format == "CSV" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            
            st.subheader("Configuration Summary")
            config_summary = {
                "Holding Period": f"{config['holding_period']} days",
                "Confidence Level": f"{config['confidence_level']*100:.1f}%",
                "Selected Tenors": ", ".join(config['selected_tenors']),
                "Rate Data Source": config['data_source'],
                "Sensitivity Source": config['sens_source']
            }
            
            st.json(config_summary)
        else:
            st.warning("Please configure data sources and calculate risk first.")


def main():
    """Main entry point for the Streamlit app."""
    setup_page()
    render_main_dashboard()


if __name__ == "__main__":
    main()
