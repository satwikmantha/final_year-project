import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler
import statsmodels.api as sm
import numpy as np
import streamlit as st
import warnings


# Suppress warnings from statsmodels, which are common with ARIMA
warnings.filterwarnings("ignore")

# --- Configuration ---
FILE_PATH = "Location_Intelligence_Cybersecurity_2025_date_time_separated.csv"

# --- Data Preparation (Steps 1 & 2) ---
@st.cache_data
def prepare_data(file_path):
    st.info("Step 1: Loading and preparing data. This will run only once.")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: File not found at {file_path}. Please ensure the CSV is in the same directory.")
        return None

    # Step 1: Simulate Time (Week)
    df['Date'] = pd.to_datetime(df['Date'])
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)

    # Step 2: Cluster (Latitude, Longitude) using DBSCAN
    X = df[['Latitude', 'Longitude']]
    # Scaling is crucial for DBSCAN on geospatial data
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Note: eps and min_samples are manually set for demonstration
    db = DBSCAN(eps=0.01, min_samples=20).fit(X_scaled)
    df['Region'] = db.labels_

    st.success(f"Data prepared! Found {len(df['Region'].unique())} unique regions (clusters).")
    return df

# --- Time-Series Aggregation (Step 3) ---
@st.cache_data
def create_time_series(df):
    st.info("Step 3: Grouping data by Region, Week, and Attack Type.")
    # Group by the three features and count the attacks
    df_grouped = df.groupby(['Region', 'Week', 'Cyber Attack Type']).agg(
        Attack_Count=('ID', 'count')
    ).reset_index()
    return df_grouped

# --- Forecasting and Final Output (Steps 4 & 5) ---
def forecast_attacks(df_grouped, region, attack_type, forecast_steps):
    st.info(f"Step 4: Running ARIMA forecast for Region **{region}** and Attack Type **{attack_type}**.")

    # Filter the specific time series
    ts_data = df_grouped[
        (df_grouped['Region'] == region) &
        (df_grouped['Cyber Attack Type'] == attack_type)
    ].set_index('Week')['Attack_Count']

    if len(ts_data) < 2:
        st.warning("Not enough data points (weeks) for this combination to run ARIMA. Please select another.")
        return None, None

    try:
        # Fit ARIMA(1, 1, 1) model
        # Using a simple (1, 1, 1) order for demonstration simplicity
        model = sm.tsa.arima.ARIMA(ts_data, order=(1, 1, 1))
        model_fit = model.fit()

        # Forecast the next N steps
        forecast_result = model_fit.forecast(steps=forecast_steps)

        # Step 5: Final Output (Aggregation)
        total_forecast = forecast_result.sum()
        final_output = pd.DataFrame([{
            'Region': region,
            'Cyber Attack Type': attack_type,
            f'Forecasted_Attack_Count (Next {forecast_steps} Weeks)': round(total_forecast)
        }])

        return final_output, forecast_result

    except Exception as e:
        st.error(f"ARIMA model failed to converge or fit. Try a different combination. Error: {e}")
        return None, None

# --- Streamlit Main Function ---
def main():
    st.set_page_config(layout="wide")
    st.title("🛡️ Location Intelligence Cyber Threat Forecasting")
    st.markdown("Use this model to predict the total number of attacks for a specific **Region** and **Attack Type** over future weeks.")

    # 1. Prepare Data
    df = prepare_data(FILE_PATH)
    if df is None:
        return

    # 2. Create Grouped Time Series
    df_grouped = create_time_series(df)

    # Get unique regions and attack types for user selection
    regions = sorted(df_grouped['Region'].unique())
    attack_types = sorted(df_grouped['Cyber Attack Type'].unique())

    # --- Sidebar Inputs ---
    with st.sidebar:
        st.header("Model Parameters")
        selected_region = st.selectbox(
            '1. Select Region (Cluster ID)', 
            regions, 
            help="Region -1 contains scattered (noise) attacks, others are dense clusters."
        )
        selected_attack = st.selectbox(
            '2. Select Cyber Attack Type', 
            attack_types
        )
        forecast_weeks = st.slider(
            '3. Number of Weeks to Forecast', 
            min_value=1, 
            max_value=12, 
            value=4, 
            help="The duration of the forecast into the future."
        )
        
        st.markdown("---")
        st.caption("Model uses DBSCAN for clustering and ARIMA(1,1,1) for forecasting.")


    # --- Run Button and Output ---
    if st.button('🚀 Run Forecast'):
        
        final_output_df, forecast_series = forecast_attacks(
            df_grouped, 
            selected_region, 
            selected_attack, 
            forecast_weeks
        )

        if final_output_df is not None:
            # Display Final Aggregated Result
            st.subheader("✅ Step 5: Final Aggregated Forecast (Decision-Making Output)")
            st.dataframe(final_output_df, hide_index=True)
            
            # Display Time-Series Visualization
            st.subheader("📈 Detailed Weekly Forecast")
            
            # Prepare data for chart
            actual_data = df_grouped[
                (df_grouped['Region'] == selected_region) &
                (df_grouped['Cyber Attack Type'] == selected_attack)
            ].set_index('Week')['Attack_Count']
            
            chart_data = pd.concat([actual_data, forecast_series.rename('Forecasted_Attack_Count')], axis=1)
            chart_data['Actual_Attack_Count'] = chart_data['Attack_Count'].fillna(0) # Fill for chart consistency
            
            st.line_chart(
                chart_data[['Actual_Attack_Count', 'Forecasted_Attack_Count']], 
                use_container_width=True
            )
            st.markdown(f"The blue line shows the historical attack counts. The orange line shows the weekly forecast for the next **{forecast_weeks}** weeks.")


if __name__ == '__main__':
    main()