# COEN542 Big Data Analytics Project: Cryptocurrency Exchange Data Analysis and Price Prediction

This project implements an end-to-end big data pipeline for analyzing Bitcoin price data and cryptocurrency sentiment, computing technical indicators, correlating sentiment with price, and predicting future prices using an LSTM model. The solution is designed to run in a Google Colab environment.

## Project Description

You are required to independently research and implement a real-world Big Data solution using state-of-the-art tools and platforms. This project selects the domain of cryptocurrency analysis, defines a problem statement around price prediction and sentiment impact, and applies big data technologies to collect, store, process, analyze, and visualize large-scale datasets. The final project demonstrates an understanding of Big Data concepts, scalable tools, and end-to-end data pipelines, culminating in meaningful insights and a working application.

## Features

*   **Data Ingestion:** Collects minute-level Bitcoin OHLCV data from Kaggle and crypto news sentiment data from Hugging Face.
*   **Distributed Storage:** Stores processed data in Parquet format on Google Drive (simulating HDFS/S3).
*   **Distributed Processing:** Utilizes PySpark to aggregate price data, compute Relative Strength Index (RSI), and prepare data for analysis.
*   **Sentiment Analysis:** Integrates external sentiment data and maps it to numerical scores.
*   **Correlation Analysis:** Computes the correlation between market sentiment and Bitcoin price.
*   **Price Prediction:** Implements an LSTM neural network for short-term Bitcoin price forecasting.
*   **ML Experiment Tracking:** Uses MLflow to track model training runs, metrics (RMSE), and log the trained model.
*   **Interactive Visualization:** Presents insights and predictions through a Streamlit web dashboard with Plotly charts (candlestick, sentiment distribution, prediction vs. actual).
*   **Public Accessibility:** Employs Ngrok to expose the Streamlit dashboard via a public URL directly from Google Colab.

## Datasets

*   **Kaggle: Binance Full History (btcusd_1-min_data.csv)**
    *   **Size:** Approximately 1.4GB (original), sampled to ~700MB for Colab execution.
    *   **Content:** Minute-level historical Open, High, Low, Close, and Volume (OHLCV) for Bitcoin (BTC).
*   **Hugging Face: zeroshot/twitter-financial-news-sentiment**
    *   **Size:** Approximately 500MB.
    *   **Content:** Tweets/news snippets with pre-classified sentiment labels (positive, negative, neutral).
*   **Total Data Size Handled:** ~1.9GB

## Technologies Used

*   **PySpark:** Fast, distributed processing for data cleaning, aggregation, and feature engineering.
*   **Dask:** Scalable data handling, especially for initial large CSV processing.
*   **TensorFlow/Keras:** Deep learning framework for building the LSTM prediction model.
*   **MLflow:** Platform for managing the ML lifecycle, tracking experiments, and logging models.
*   **Streamlit:** Framework for building interactive web dashboards.
*   **Plotly:** Library for creating interactive visualizations within Streamlit.
*   **Kaggle API:** Programmatic access to Kaggle datasets.
*   **Hugging Face `datasets`:** Library for easy loading of NLP/ML datasets.
*   **Google Colab:** Cloud-based Jupyter environment for execution and resource management.
*   **Ngrok:** Creates a secure tunnel to expose the local Streamlit app to the internet.

## Setup and How to Run

1.  **Open in Google Colab:** The `main.py` script is designed to be run in a Google Colab notebook.
2.  **Install Dependencies:**
    The script begins by installing all necessary Python libraries.
    ```bash
    !pip install pandas dask pyspark tensorflow mlflow streamlit datasets kaggle pyngrok -q
    ```
3.  **Kaggle API Token:**
    You will be prompted to upload your `kaggle.json` file.
    *   Go to Kaggle -> Account -> Create New API Token.
    *   Download `kaggle.json`.
    *   When prompted by the script, upload this file.
4.  **Google Drive Mounting:**
    The script will ask for permission to mount your Google Drive. This is used for persistent storage of processed data. Grant the necessary permissions.
5.  **Ngrok Authentication Token:**
    Replace `"YOUR_NGROK_AUTH_TOKEN_HERE"` in `main.py` with your actual Ngrok authentication token.
    *   Sign up/Log in to Ngrok: [https://dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken)
    *   Copy your Authtoken.
    *   Paste it into the `NGROK_AUTH_TOKEN` variable in `main.py`.
6.  **Run the Script:**
    Execute all cells in the `main.py` (Colab notebook) sequentially.
    *   The script will download datasets, process them, train the LSTM model, and then launch the Streamlit app.
7.  **Access the Dashboard:**
    After the script completes (especially the Ngrok section), a public URL will be printed in the Colab output. Copy and paste this URL into your web browser to access the interactive Streamlit dashboard.

## Outputs and Results Overview

*   **Ingestion & Processing:**
    *   Kaggle Dataset Row Count (Raw): 7,199,677
    *   Sampled Kaggle Dataset Row Count: 719,968
    *   Kaggle Aggregated Hourly Row Count: 119,785
    *   Combined Dataset Row Count: 119,785
    *   Sentiment Distribution (after processing): Neutral (99,648), Positive (11,505), Negative (8,632)
*   **Analysis Metrics:**
    *   **Sentiment-Price Correlation:** Approximately 0.095 (indicating a weak positive correlation).
    *   **LSTM Model RMSE:** Approximately 0.147 (indicating the average prediction error magnitude).
*   **Streamlit Dashboard:**
    *   Interactive candlestick chart of Bitcoin prices with overlaid RSI.
    *   Bar chart visualizing the distribution of sentiments.
    *   Line chart comparing actual vs. predicted Bitcoin prices on the test set.
    *   Display of key metrics and textual insights.

## Code Structure

*   `main.py`: The main Python script that orchestrates the entire pipeline, from data ingestion to launching the Streamlit app via Ngrok.
*   `app.py`: The Streamlit application script, defining the layout and content of the interactive dashboard.

## Important Note

*   **Originality is essential.** Plagiarized or recycled work will receive a zero score.
*   The `main.py` script is designed for Google Colab. If running locally, you would need to adjust file paths, Kaggle API setup, and Ngrok integration methods.
*   Ensure your Ngrok auth token is correctly configured for the Streamlit app to be publicly accessible.