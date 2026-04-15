import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import yfinance as yf

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# =========================
# 1. CONFIG
# =========================
TICKERS = [
    "AAPL", "MSFT", "NVDA",      # Technology
    "JPM", "GS",                 # Finance
    "JNJ", "PFE",                # Healthcare
    "XOM", "CVX",                # Energy
    "KO", "PG",                  # Consumer
    "CAT", "BA"                  # Industrials
]

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

RAW_DATA_PATH = "data/raw/stock_prices.csv"
PROCESSED_RETURNS_PATH = "data/processed/stock_returns.csv"

PLOTS_DIR = "outputs/plots"


# =========================
# 2. CREATE FOLDERS
# =========================
def create_folders():
    folders = [
        "data/raw",
        "data/processed",
        "outputs/plots",
        "outputs/reports",
        "src"
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)


# =========================
# 3. DOWNLOAD DATA
# =========================
def download_stock_data(tickers, start_date, end_date):
    print("Downloading stock data...")

    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No data downloaded. Check ticker symbols or internet connection.")

    # Use Close prices
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = tickers[:1]

    prices.to_csv(RAW_DATA_PATH)
    print(f"Raw stock prices saved to {RAW_DATA_PATH}")

    return prices


# =========================
# 4. LOAD / CLEAN DATA
# =========================
def load_and_clean_data():
    print("Loading and cleaning data...")

    prices = pd.read_csv(RAW_DATA_PATH, index_col=0, parse_dates=True)

    # Forward fill missing values
    prices = prices.ffill()

    # Drop columns still containing missing values
    prices = prices.dropna(axis=1, how="any")

    print("Cleaned price data shape:", prices.shape)
    return prices


# =========================
# 5. COMPUTE RETURNS
# =========================
def compute_log_returns(prices):
    print("Computing log returns...")

    returns = np.log(prices / prices.shift(1)).dropna()
    returns.to_csv(PROCESSED_RETURNS_PATH)

    print(f"Returns saved to {PROCESSED_RETURNS_PATH}")
    print("Returns shape:", returns.shape)
    return returns


# =========================
# 6. TIME SERIES PLOT
# =========================
def plot_price_series(prices):
    plt.figure(figsize=(14, 6))
    for col in prices.columns:
        plt.plot(prices.index, prices[col], label=col, linewidth=1)

    plt.title("Stock Price Time Series")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Close Price")
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/price_time_series.png")
    plt.show()


# =========================
# 7. RETURN DISTRIBUTION
# =========================
def plot_return_distribution(returns):
    plt.figure(figsize=(12, 6))
    for col in returns.columns[:5]:
        sns.histplot(returns[col], bins=50, kde=True, stat="density", alpha=0.4, label=col)

    plt.title("Distribution of Daily Log Returns")
    plt.xlabel("Log Return")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/return_distribution.png")
    plt.show()


# =========================
# 8. CORRELATION HEATMAP
# =========================
def plot_correlation_heatmap(returns):
    corr_matrix = returns.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=False, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of Stock Returns")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png")
    plt.show()

    return corr_matrix


# =========================
# 9. ROLLING CORRELATION
# =========================
def plot_rolling_correlation(returns, stock1="AAPL", stock2="MSFT", window=30):
    if stock1 not in returns.columns or stock2 not in returns.columns:
        print(f"Skipping rolling correlation: {stock1} or {stock2} not found.")
        return

    rolling_corr = returns[stock1].rolling(window=window).corr(returns[stock2])

    plt.figure(figsize=(12, 5))
    plt.plot(rolling_corr.index, rolling_corr)
    plt.title(f"{window}-Day Rolling Correlation: {stock1} vs {stock2}")
    plt.xlabel("Date")
    plt.ylabel("Correlation")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/rolling_correlation_{stock1}_{stock2}.png")
    plt.show()


# =========================
# 10. PCA
# =========================
def perform_pca(returns):
    scaler = StandardScaler()

    # Transpose so each stock becomes one sample
    scaled_data = scaler.fit_transform(returns.T)

    pca = PCA(n_components=2)
    components = pca.fit_transform(scaled_data)

    pca_df = pd.DataFrame(
        components,
        columns=["PC1", "PC2"],
        index=returns.columns
    )

    plt.figure(figsize=(10, 8))
    plt.scatter(pca_df["PC1"], pca_df["PC2"])

    for stock in pca_df.index:
        plt.text(pca_df.loc[stock, "PC1"], pca_df.loc[stock, "PC2"], stock)

    plt.title("PCA of Stock Return Behavior")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% variance)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/pca_stocks.png")
    plt.show()

    return pca_df


# =========================
# 11. CORRELATION NETWORK
# =========================
def build_correlation_network(corr_matrix, threshold=0.6):
    G = nx.Graph()

    for stock in corr_matrix.columns:
        G.add_node(stock)

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_value = corr_matrix.iloc[i, j]

            if abs(corr_value) >= threshold:
                G.add_edge(
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    weight=corr_value
                )

    print("Network nodes:", G.number_of_nodes())
    print("Network edges:", G.number_of_edges())

    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42)

    edge_widths = [abs(G[u][v]["weight"]) * 4 for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_size=900, alpha=0.85)
    nx.draw_networkx_labels(G, pos, font_size=9)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6)

    plt.title(f"Correlation Network Graph (|correlation| >= {threshold})")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/correlation_network.png")
    plt.show()

    return G


# =========================
# 12. NETWORK METRICS
# =========================
def compute_network_metrics(G):
    if G.number_of_nodes() == 0:
        print("Empty graph. No metrics to compute.")
        return pd.DataFrame()

    degree_centrality = nx.degree_centrality(G)
    betweenness_centrality = nx.betweenness_centrality(G)

    metrics_df = pd.DataFrame({
        "Degree Centrality": degree_centrality,
        "Betweenness Centrality": betweenness_centrality
    }).sort_values(by="Degree Centrality", ascending=False)

    print("\nTop influential stocks in network:")
    print(metrics_df.head(10))

    metrics_df.to_csv("outputs/reports/network_metrics.csv")
    return metrics_df


# =========================
# 13. MAIN
# =========================
def main():
    create_folders()

    prices = download_stock_data(TICKERS, START_DATE, END_DATE)
    prices = load_and_clean_data()

    returns = compute_log_returns(prices)

    plot_price_series(prices)
    plot_return_distribution(returns)

    corr_matrix = plot_correlation_heatmap(returns)

    plot_rolling_correlation(returns, stock1="AAPL", stock2="MSFT", window=30)

    perform_pca(returns)

    G = build_correlation_network(corr_matrix, threshold=0.6)
    compute_network_metrics(G)

    print("\nProject execution completed successfully.")


if __name__ == "__main__":
    main()