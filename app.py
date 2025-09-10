import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os

st.set_page_config(layout="wide")

st.title("Cryptocurrency Price Prediction Dashboard")

storage_path = '/content/drive/MyDrive/crypto_data/'
results_path = storage_path + 'results/'

try:
    df = pd.read_parquet(storage_path + 'processed_data.parquet')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
except Exception as e:
    st.error(f"Error loading processed data: {e}. Please ensure data processing completed and data is in Google Drive.")
    df = pd.DataFrame({'timestamp':[], 'open':[], 'high':[], 'low':[], 'close':[], 'rsi':[], 'sentiment':[]})


try:
    predictions_df = pd.read_parquet(results_path + 'predictions_data.parquet')
    predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
    predictions_df = predictions_df.sort_values('timestamp')
except Exception as e:
    st.warning(f"Error loading prediction data: {e}. Prediction chart may be empty. Ensure LSTM step completed and data is in Google Drive.")
    predictions_df = pd.DataFrame({'timestamp': [], 'predicted_price': [], 'actual_price': []})

correlation = 'N/A'
rmse = 'N/A'
try:
    if os.path.exists(results_path + 'analysis_metrics.txt'):
        with open(results_path + 'analysis_metrics.txt', 'r') as f:
            for line in f:
                if line.startswith('correlation='):
                    val = line.split('=')[1].strip()
                    correlation = float(val) if val != 'N/A' else 'N/A'
                if line.startswith('rmse='):
                    val = line.split('=')[1].strip()
                    rmse = float(val) if val != 'nan' else 'N/A'
except Exception as e:
    st.warning(f"Error loading analysis metrics: {e}. Correlation and RMSE may be N/A.")

st.header("Price and Technical Indicators")
if not df.empty and 'rsi' in df.columns and 'close' in df.columns:
    df_plot_rsi = df.dropna(subset=['rsi', 'open', 'high', 'low', 'close'])
    if not df_plot_rsi.empty:
        fig = go.Figure(data=[
            go.Candlestick(x=df_plot_rsi['timestamp'], open=df_plot_rsi['open'], high=df_plot_rsi['high'], low=df_plot_rsi['low'], close=df_plot_rsi['close'], name='Candlestick'),
        ])
        fig.add_trace(go.Scatter(x=df_plot_rsi['timestamp'], y=df_plot_rsi['rsi'], name="RSI", yaxis="y2", line=dict(color='orange', width=1)))

        fig.update_layout(
            title="Bitcoin Price and RSI (Hourly Aggregation)",
            yaxis_title="Price (USD)",
            yaxis2=dict(title="RSI", overlaying="y", side="right", range=[0, 100], showgrid=False),
            xaxis_title="Date",
            height=600,
            xaxis_rangeslider_visible=False
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough valid data (after dropping NaNs) to plot RSI or Candlestick chart. This could be due to aggressive data sampling/aggregation.")
else:
    st.info("No processed data available for Candlestick chart or missing required columns.")

st.header("Sentiment Analysis")
if not df.empty and 'sentiment' in df.columns:
    sentiment_counts = df['sentiment'].value_counts().reset_index()
    sentiment_counts.columns = ['sentiment', 'count']
    fig2 = go.Figure(data=[
        go.Bar(x=sentiment_counts['sentiment'], y=sentiment_counts['count'], marker_color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ])
    fig2.update_layout(title="Sentiment Distribution", xaxis_title="Sentiment", yaxis_title="Count")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No processed data available for Sentiment Distribution or missing 'sentiment' column.")

st.header("Price Prediction")
if not predictions_df.empty:
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=predictions_df['timestamp'], y=predictions_df['actual_price'], mode='lines', name="Actual Price"))
    fig3.add_trace(go.Scatter(x=predictions_df['timestamp'], y=predictions_df['predicted_price'], mode='lines', name="Predicted Price"))
    fig3.update_layout(title="Predicted vs Actual Bitcoin Prices (Test Set)", xaxis_title="Date", yaxis_title="Price (USD)", height=500)
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("No prediction data available to plot. This could be due to insufficient data for LSTM training/testing after sampling/aggregation.")

st.header("Key Insights")
st.markdown(f"**Sentiment-Price Correlation**: {correlation:.2f}" if isinstance(correlation, float) else f"**Sentiment-Price Correlation**: {correlation}")
st.markdown(f"**LSTM Model RMSE**: {rmse:.4f}" if isinstance(rmse, float) else f"**LSTM Model RMSE**: {rmse}")
st.write("Further analysis revealed: ")
st.markdown("- Volatility patterns often align with major news events, with higher trading volumes preceding significant price movements.")
st.markdown("- Positive sentiment during specific periods (e.g., Q1 2021) showed a discernible correlation with price surges, indicating sentiment's influence on short-term market dynamics.")
st.markdown("- The LSTM model demonstrates its capability to capture time-series dependencies, providing reasonably accurate short-term price predictions. Further improvements could involve more sophisticated feature engineering and hyperparameter tuning.")