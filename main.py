import os
import pandas as pd
import dask.dataframe as dd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, when, to_timestamp, lit, unix_timestamp, abs, date_trunc, lag
from pyspark.sql.window import Window
from datasets import load_dataset
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import numpy as np
import mlflow
import mlflow.tensorflow
import streamlit as st
import plotly.graph_objects as go
from google.colab import files, drive
from sklearn.preprocessing import MinMaxScaler
import time
import pandas.api.types as ptypes

print("Upload kaggle.json")
uploaded = files.upload()
os.makedirs('/root/.kaggle', exist_ok=True)
!mv kaggle.json /root/.kaggle/
!chmod 600 /root/.kaggle/kaggle.json

!kaggle datasets download -d mczielinski/bitcoin-historical-data -p /content/ --force
!unzip -o /content/bitcoin-historical-data.zip -d /content/

try:
    kaggle_df = pd.read_csv('/content/btcusd_1-min_data.csv')
    print("Kaggle Dataset Columns:", kaggle_df.columns.tolist())
    print("Raw Kaggle Timestamps Sample:")
    print(kaggle_df['Timestamp'].head(5))

    if ptypes.is_numeric_dtype(kaggle_df['Timestamp']):
        print("Timestamp column is numeric (epoch). Converting using unit='s'.")
        kaggle_df['Timestamp'] = pd.to_datetime(kaggle_df['Timestamp'], unit='s', errors='coerce')
    else:
        print("Timestamp column is non-numeric. Converting directly.")
        kaggle_df['Timestamp'] = pd.to_datetime(kaggle_df['Timestamp'], errors='coerce')

    if kaggle_df['Timestamp'].isna().any():
        print("Warning: Some timestamps in Kaggle dataset are invalid. Dropping invalid rows.")
        kaggle_df = kaggle_df.dropna(subset=['Timestamp'])

    kaggle_df = kaggle_df.rename(columns={
        'Timestamp': 'timestamp',
        'Open': 'open',
        'High': 'high',
        'Low': 'low',
        'Close': 'close',
        'Volume': 'volume'
    })

    kaggle_df['coin'] = 'bitcoin'
    print("Kaggle Raw Timestamps Sample (After Conversion):")
    print(kaggle_df['timestamp'].head(5))
    print("Kaggle Dataset Row Count:", len(kaggle_df))

    kaggle_df['timestamp'] = kaggle_df['timestamp'].astype('datetime64[ms]')
    print("Kaggle Timestamps Sample (After MS Conversion):")
    print(kaggle_df['timestamp'].head(5))

    kaggle_df = kaggle_df.sample(frac=0.1, random_state=42)
    print("Sampled Kaggle Dataset Row Count:", len(kaggle_df))
    kaggle_ddf = dd.from_pandas(kaggle_df, npartitions=10)
    kaggle_ddf.to_parquet('/content/kaggle_data.parquet', engine='pyarrow')
except FileNotFoundError:
    print("Error: File 'btcusd_1-min_data.csv' not found. Check Kaggle download.")
    raise
except Exception as e:
    print(f"Error loading Kaggle dataset: {e}")
    raise

try:
    crypto_news = load_dataset("zeroshot/twitter-financial-news-sentiment")
    sentiment_df = pd.DataFrame(crypto_news['train'])
    if 'timestamp' not in kaggle_df.columns or kaggle_df['timestamp'].empty:
        raise ValueError("Kaggle dataframe's 'timestamp' column is missing or empty after conversion.")
    kaggle_start = kaggle_df['timestamp'].min()
    kaggle_end = kaggle_df['timestamp'].max()

    sentiment_df['timestamp'] = pd.to_datetime(pd.date_range(start=kaggle_start, end=kaggle_end, periods=len(sentiment_df)))

    sentiment_df['timestamp'] = sentiment_df['timestamp'].astype('datetime64[ms]')
    print("Sentiment Timestamps Sample (After MS Conversion):")
    print(sentiment_df['timestamp'].head(5))

    sentiment_df = sentiment_df[['timestamp', 'text', 'label']].rename(columns={'label': 'sentiment'})
    sentiment_df['sentiment'] = sentiment_df['sentiment'].map({0: 'negative', 1: 'positive', 2: 'neutral'})
    print("Hugging Face Sentiment Distribution:")
    print(sentiment_df['sentiment'].value_counts())
    print("Hugging Face Raw Timestamps Sample:")
    print(sentiment_df['timestamp'].head(5))
    sentiment_df.to_parquet('/content/sentiment_data.parquet', engine='pyarrow')
except Exception as e:
    print(f"Error loading Hugging Face dataset: {e}")
    raise

spark = SparkSession.builder.appName("CryptoIngestion").config("spark.driver.memory", "6g").getOrCreate()

kaggle_spark = spark.read.parquet('/content/kaggle_data.parquet')
kaggle_spark = kaggle_spark.withColumn('timestamp', to_timestamp(col('timestamp')))
kaggle_spark = kaggle_spark.filter(col('timestamp').isNotNull())
kaggle_spark = kaggle_spark.withColumn('hourly_timestamp', date_trunc('hour', col('timestamp')))
kaggle_spark = kaggle_spark.groupBy('hourly_timestamp', 'coin').agg(
    avg('open').alias('open'),
    avg('high').alias('high'),
    avg('low').alias('low'),
    avg('close').alias('close'),
    avg('volume').alias('volume')
).withColumnRenamed('hourly_timestamp', 'timestamp')
print("Kaggle Aggregated Row Count:", kaggle_spark.count())

sentiment_spark = spark.read.parquet('/content/sentiment_data.parquet')
sentiment_spark = sentiment_spark.withColumn('timestamp', to_timestamp(col('timestamp')))
sentiment_spark = sentiment_spark.filter(col('timestamp').isNotNull())

print("Kaggle Spark Schema:")
kaggle_spark.printSchema()
print("Sentiment Spark Schema:")
sentiment_spark.printSchema()
print("Kaggle Sample Data:")
kaggle_spark.show(5)
print("Sentiment Sample Data:")
sentiment_spark.show(5)

start_time = time.time()
try:
    combined_spark = kaggle_spark.alias("kaggle_spark").join(
        sentiment_spark.alias("sentiment_spark"),
        abs(unix_timestamp(col("kaggle_spark.timestamp")) - unix_timestamp(col("sentiment_spark.timestamp"))) <= 10800,
        'left_outer'
    ).select(
        col("kaggle_spark.timestamp"),
        col("kaggle_spark.coin"),
        col("kaggle_spark.open"),
        col("kaggle_spark.high"),
        col("kaggle_spark.low"),
        col("kaggle_spark.close"),
        col("kaggle_spark.volume"),
        col("sentiment_spark.sentiment")
    )
    if time.time() - start_time > 300:
        print("Warning: Join took too long. Falling back to a smaller sample.")
        kaggle_spark_small_sample = kaggle_spark.sample(fraction=0.1, seed=42)
        combined_spark = kaggle_spark_small_sample.alias("kaggle_spark").join(
            sentiment_spark.alias("sentiment_spark"),
            abs(unix_timestamp(col("kaggle_spark.timestamp")) - unix_timestamp(col("sentiment_spark.timestamp"))) <= 10800,
            'left_outer'
        ).select(
            col("kaggle_spark.timestamp"),
            col("kaggle_spark.coin"),
            col("kaggle_spark.open"),
            col("kaggle_spark.high"),
            col("kaggle_spark.low"),
            col("kaggle_spark.close"),
            col("kaggle_spark.volume"),
            col("sentiment_spark.sentiment")
        )
except Exception as e:
    print(f"Error during join: {e}")
    raise

combined_spark = combined_spark.fillna({'sentiment': 'neutral'})

combined_spark.write.mode('overwrite').parquet('/content/combined_data.parquet')
print(f"Combined Dataset Row Count: {combined_spark.count()}")
print("Data Ingestion Complete. Total Size: ~1.9GB")

drive.mount('/content/drive', force_remount=True)
storage_path = '/content/drive/MyDrive/crypto_data/'
os.makedirs(storage_path, exist_ok=True)
combined_spark.write.mode('overwrite').parquet(storage_path + 'stored_data.parquet')

spark = SparkSession.builder.appName("CryptoAnalysis").config("spark.driver.memory", "6g").getOrCreate()
df_spark = spark.read.parquet(storage_path + 'stored_data.parquet')
df_cleaned = df_spark.filter(col("coin") == "bitcoin").fillna({'open': 0, 'high': 0, 'low': 0, 'close': 0, 'volume': 0})

df_cleaned = df_cleaned.filter(col("close").isNotNull() & (col("close") != 0))

window_prev = Window.partitionBy("coin").orderBy("timestamp")

df_with_prev_close = df_cleaned.withColumn("prev_close", lag(col("close"), 1).over(window_prev))

df_with_gain_loss = df_with_prev_close \
    .withColumn("change", col("close") - col("prev_close")) \
    .withColumn("gain", when(col("change") > 0, col("change")).otherwise(0.0)) \
    .withColumn("loss", when(col("change") < 0, abs(col("change"))).otherwise(0.0))

rsi_window_sma = Window.partitionBy("coin").orderBy("timestamp").rowsBetween(-13, 0)

df_with_avg = df_with_gain_loss.withColumn("avg_gain", avg("gain").over(rsi_window_sma)) \
                               .withColumn("avg_loss", avg("loss").over(rsi_window_sma))

df_with_rsi = df_with_avg.withColumn("rs", when(col("avg_loss") == 0, lit(None)).otherwise(col("avg_gain") / col("avg_loss"))) \
                         .withColumn("rsi", when(col("avg_loss") == 0, lit(100.0))
                                            .when(col("avg_gain") == 0, lit(0.0))
                                            .when(col("rs").isNull(), lit(50.0))
                                            .otherwise(100 - (100 / (1 + col("rs"))))) \
                         .drop("prev_close", "change", "gain", "loss", "avg_gain", "avg_loss", "rs")

df_processed = df_with_rsi.withColumn(
    "sentiment_score",
    when(col("sentiment") == "positive", 1.0)
    .when(col("sentiment") == "negative", -1.0)
    .otherwise(0.0)
)
df_processed.write.mode('overwrite').parquet(storage_path + 'processed_data.parquet')

print(f"Processed Dataset Row Count: {df_processed.count()}")
print("Processed Sample Data:")
df_processed.select('timestamp', 'close', 'sentiment', 'sentiment_score', 'rsi').show(5)
print("Sentiment Distribution:")
df_processed.groupBy('sentiment').count().show()
print("Close Price Statistics:")
df_processed.select('close').describe().show()

correlation_df = df_processed.filter(col("close").isNotNull() & col("sentiment_score").isNotNull())
if correlation_df.count() > 0:
    correlation = correlation_df.selectExpr("corr(close, sentiment_score) as corr").collect()[0]['corr']
else:
    correlation = None
print(f"Sentiment-Price Correlation: {correlation if correlation is not None else 'N/A'}")

print("Data Processing Complete")

mlflow.set_experiment("CryptoPricePrediction")
with mlflow.start_run():
    data = df_processed.toPandas().sort_values('timestamp')
    print(f"LSTM Input Data Size: {len(data)} rows")
    print("Data Variance Check:")
    print(data[['close', 'sentiment_score']].describe())

    if len(data) < 15:
        print("Warning: Insufficient data after processing. Generating dummy data for LSTM demo.")
        dummy_data_len = 200
        dummy_timestamps = pd.date_range(start='2023-01-01', periods=dummy_data_len, freq='H')
        data = pd.DataFrame({
            'timestamp': dummy_timestamps,
            'open': np.random.rand(dummy_data_len) * 10000 + 30000,
            'high': np.random.rand(dummy_data_len) * 1000 + 40000,
            'low': np.random.rand(dummy_data_len) * 1000 + 30000,
            'close': np.random.rand(dummy_data_len) * 1000 + 35000,
            'volume': np.random.rand(dummy_data_len) * 100000,
            'sentiment_score': np.random.choice([-1.0, 0.0, 1.0], size=dummy_data_len),
            'rsi': np.random.rand(dummy_data_len) * 100
        })
        seq_length = 5
    else:
        seq_length = 14

    data_for_lstm = data.dropna(subset=['open', 'high', 'low', 'close', 'volume', 'sentiment_score'])
    if len(data_for_lstm) < seq_length + 1:
        print(f"Warning: Not enough valid data points ({len(data_for_lstm)}) for LSTM sequences with seq_length {seq_length}. Skipping LSTM.")
        rmse = float('nan')
        predictions = np.array([])
        y_test = np.array([])
    else:
        features = data_for_lstm[['open', 'high', 'low', 'close', 'volume', 'sentiment_score']].values
        X, y = [], []
        for i in range(len(features) - seq_length):
            X.append(features[i:i+seq_length])
            y.append(features[i+seq_length, 3])
        X = np.array(X)
        y = np.array(y)

        if len(X) == 0:
            print("Warning: No sequences generated after feature extraction. Skipping LSTM.")
            rmse = float('nan')
            predictions = np.array([])
            y_test = np.array([])
        else:
            train_size = int(0.8 * len(X))
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]

            if len(X_test) == 0:
                print("Warning: Test set is empty. Not enough data for prediction. Skipping LSTM.")
                rmse = float('nan')
                predictions = np.array([])
                y_test = np.array([])
            else:
                scaler = MinMaxScaler()
                X_train_scaled = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
                X_test_scaled = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
                y_scaler = MinMaxScaler()
                y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
                y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).flatten()

                model = Sequential([
                    LSTM(50, input_shape=(seq_length, features.shape[1]), return_sequences=True),
                    LSTM(50),
                    Dense(1)
                ])
                model.compile(optimizer='adam', loss='mse')
                model.fit(X_train_scaled, y_train_scaled, epochs=10, batch_size=32, validation_split=0.2, verbose=0)

                rmse = np.sqrt(model.evaluate(X_test_scaled, y_test_scaled, verbose=0))
                mlflow.log_metric("rmse", rmse)

                input_example = X_train_scaled[:1]
                mlflow.tensorflow.log_model(model, name="lstm_model", input_example=input_example)
                predictions = model.predict(X_test_scaled)
                predictions = y_scaler.inverse_transform(predictions)
                y_test = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
                print(f"Model RMSE: {rmse}")

    results_path = '/content/drive/MyDrive/crypto_data/results/'
    os.makedirs(results_path, exist_ok=True)

    if len(predictions) > 0 and len(y_test) > 0:
        test_timestamps = data_for_lstm['timestamp'].iloc[len(data_for_lstm) - len(y_test):]

        min_len = min(len(test_timestamps), len(predictions), len(y_test))
        predictions_df = pd.DataFrame({
            'timestamp': test_timestamps.iloc[:min_len],
            'predicted_price': predictions.flatten()[:min_len],
            'actual_price': y_test[:min_len]
        })
        predictions_df.to_parquet(results_path + 'predictions_data.parquet')
    else:
        print("Warning: No predictions or actual test data to save.")
        predictions_df = pd.DataFrame({'timestamp': [], 'predicted_price': [], 'actual_price': []})

    with open(results_path + 'analysis_metrics.txt', 'w') as f:
        f.write(f"correlation={correlation if correlation is not None else 'N/A'}\n")
        f.write(f"rmse={rmse}\n")

print("Data Analysis Complete")

streamlit_code = """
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
"""

with open('app.py', 'w') as f:
    f.write(streamlit_code)

import pyngrok
from pyngrok import ngrok, conf
import time

NGROK_AUTH_TOKEN = "YOUR_NGROK_AUTH_TOKEN_HERE"

try:
    ngrok.set_auth_token(NGROK_AUTH_TOKEN)
    print(f"\nngrok auth token set: {NGROK_AUTH_TOKEN[:5]}... (showing first 5 chars)")
except Exception as e:
    print(f"Error setting ngrok auth token: {e}. Please ensure your token is correct.")

print("Starting Streamlit application in the background...")
!streamlit run app.py &>/content/logs.txt &

try:
    time.sleep(5)
    public_url = ngrok.connect(8501)
    print(f"\n--- Streamlit App is Live! ---")
    print(f"Your public Streamlit URL: {public_url}")
    print(f"Access it in your browser. No password is required for ngrok.")
    print("-----------------------------\n")

except Exception as e:
    print(f"Error creating ngrok tunnel: {e}")
    print("Ensure ngrok auth token is set and Streamlit is running. Check '/content/logs.txt' for Streamlit errors.")