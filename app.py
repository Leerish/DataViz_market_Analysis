import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import yfinance as yf

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler



st.set_page_config(page_title="Financial Market Structure Analysis", layout="wide")

st.title("Financial Market Structure Analysis Using Correlation Network Visualization")
st.markdown("Analyze stock relationships using correlation, PCA, rolling correlation, and network graphs.")


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA",
    "JPM", "GS",
    "JNJ", "PFE",
    "XOM", "CVX",
    "KO", "PG",
    "CAT", "BA"
]

SECTOR_MAP = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "JPM": "Finance",
    "GS": "Finance",
    "JNJ": "Healthcare",
    "PFE": "Healthcare",
    "XOM": "Energy",
    "CVX": "Energy",
    "KO": "Consumer",
    "PG": "Consumer",
    "CAT": "Industrials",
    "BA": "Industrials"
}

SECTOR_COLORS = {
    "Technology": "skyblue",
    "Finance": "lightgreen",
    "Healthcare": "lightcoral",
    "Energy": "orange",
    "Consumer": "violet",
    "Industrials": "khaki"
}


@st.cache_data
def load_data(tickers, start_date, end_date):
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = tickers[:1]

    prices = prices.ffill().dropna(axis=1, how="any")
    return prices


def compute_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()


def plot_price_series(prices):
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in prices.columns:
        ax.plot(prices.index, prices[col], label=col, linewidth=1)
    ax.set_title("Stock Price Time Series")
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Close Price")
    ax.legend(ncol=3, fontsize=8)
    return fig


def plot_return_distribution(returns):
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in returns.columns[:min(5, len(returns.columns))]:
        sns.histplot(returns[col], bins=50, kde=True, stat="density", alpha=0.35, label=col, ax=ax)
    ax.set_title("Distribution of Daily Log Returns")
    ax.set_xlabel("Log Return")
    ax.set_ylabel("Density")
    ax.legend()
    return fig

def plot_return_series(returns):
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in returns.columns:
        ax.plot(returns.index, returns[col], label=col, linewidth=1)
    ax.set_title("Daily Log Return Time Series")
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return")
    ax.legend(ncol=3, fontsize=8)
    return fig

def plot_heatmap(returns):
    corr_matrix = returns.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap of Stock Returns")
    return fig, corr_matrix


def plot_rolling_corr(returns, stock1, stock2, window):
    fig, ax = plt.subplots(figsize=(12, 5))
    rolling_corr = returns[stock1].rolling(window=window).corr(returns[stock2])
    ax.plot(rolling_corr.index, rolling_corr)
    ax.set_title(f"{window}-Day Rolling Correlation: {stock1} vs {stock2}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Correlation")
    return fig


def perform_pca(returns):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(returns.T)

    pca = PCA(n_components=2)
    components = pca.fit_transform(scaled)

    pca_df = pd.DataFrame(components, columns=["PC1", "PC2"], index=returns.columns)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(pca_df["PC1"], pca_df["PC2"])

    for stock in pca_df.index:
        ax.text(pca_df.loc[stock, "PC1"], pca_df.loc[stock, "PC2"], stock)

    ax.set_title("PCA of Stock Return Behavior")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% variance)")
    return fig, pca_df


def build_network(corr_matrix, threshold):
    G = nx.Graph()

    for stock in corr_matrix.columns:
        G.add_node(stock)

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= threshold:
                G.add_edge(corr_matrix.columns[i], corr_matrix.columns[j], weight=corr_val)

    return G


def plot_network(G):
    fig, ax = plt.subplots(figsize=(12, 8))

    pos = nx.spring_layout(G, seed=42)

    node_colors = []
    for node in G.nodes():
        sector = SECTOR_MAP.get(node, "Other")
        node_colors.append(SECTOR_COLORS.get(sector, "lightgray"))

    edge_widths = [abs(G[u][v]["weight"]) * 4 for u, v in G.edges()] if G.edges() else []

    nx.draw_networkx_nodes(G, pos, node_size=1200, node_color=node_colors, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6, ax=ax)

    ax.set_title("Correlation Network Graph")
    ax.axis("off")
    return fig


def network_metrics(G):
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    degree = nx.degree_centrality(G)
    between = nx.betweenness_centrality(G)

    df = pd.DataFrame({
        "Stock": list(degree.keys()),
        "Degree Centrality": list(degree.values()),
        "Betweenness Centrality": [between[k] for k in degree.keys()]
    }).sort_values(by="Degree Centrality", ascending=False)

    return df


st.sidebar.header("Controls")

selected_tickers = st.sidebar.multiselect(
    "Select Stocks",
    DEFAULT_TICKERS,
    default=DEFAULT_TICKERS[:8]
)

start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2025-12-31"))

threshold = st.sidebar.slider("Correlation Threshold", 0.1, 1.0, 0.6, 0.05)
window = st.sidebar.slider("Rolling Correlation Window", 10, 120, 30, 5)

if len(selected_tickers) < 2:
    st.warning("Please select at least 2 stocks.")
    st.stop()

prices = load_data(selected_tickers, start_date, end_date)

if prices.empty:
    st.error("No data could be loaded.")
    st.stop()

returns = compute_returns(prices)

st.subheader("Dataset Preview")
st.dataframe(prices.tail())

col1, col2 = st.columns(2)

with col1:
    st.pyplot(plot_price_series(prices))

with col2:
    st.pyplot(plot_return_distribution(returns))

heatmap_fig, corr_matrix = plot_heatmap(returns)
st.subheader("Correlation Heatmap")
st.pyplot(heatmap_fig)
st.info("Higher correlations indicate strong co-movement between stocks, often reflecting sector-level dependencies.")

st.subheader("Rolling Correlation")
stock1 = st.selectbox("Select First Stock", selected_tickers, index=0)
stock2 = st.selectbox("Select Second Stock", selected_tickers, index=1 if len(selected_tickers) > 1 else 0)

if stock1 != stock2:
    st.pyplot(plot_rolling_corr(returns, stock1, stock2, window))
else:
    st.info("Choose two different stocks for rolling correlation.")

st.info("Rolling correlation shows how relationships between stocks change over time, especially during market volatility.")

st.subheader("PCA Visualization")
pca_fig, pca_df = perform_pca(returns)
st.pyplot(pca_fig)
st.dataframe(pca_df)
st.info("PCA reduces dimensionality and reveals hidden patterns where similar stocks cluster together based on behavior.")


st.subheader("Correlation Network")
G = build_network(corr_matrix, threshold)
st.pyplot(plot_network(G))
st.info("The network graph highlights clusters of highly correlated stocks and identifies influential nodes in the market.")

st.write(f"**Nodes:** {G.number_of_nodes()} | **Edges:** {G.number_of_edges()}")

metrics_df = network_metrics(G)
st.subheader("Network Metrics")
st.dataframe(metrics_df)

st.subheader("Sector Legend")

legend_df = pd.DataFrame({
    "Sector": list(SECTOR_COLORS.keys()),
    "Color": list(SECTOR_COLORS.values())
})

st.dataframe(legend_df)


st.subheader("Return Time Series")
st.pyplot(plot_return_series(returns))

st.subheader("Top Correlated Pairs")

# 🔥 Fix duplicate column name issue
corr_matrix.index.name = None
corr_matrix.columns.name = None

corr_pairs = corr_matrix.stack().reset_index()
corr_pairs.columns = ["Stock1", "Stock2", "Correlation"]

# remove self correlations
corr_pairs = corr_pairs[corr_pairs["Stock1"] != corr_pairs["Stock2"]]

# absolute correlation
corr_pairs["AbsCorrelation"] = corr_pairs["Correlation"].abs()

# remove duplicate pairs
corr_pairs["PairKey"] = corr_pairs.apply(
    lambda x: "-".join(sorted([x["Stock1"], x["Stock2"]])), axis=1
)

corr_pairs = corr_pairs.drop_duplicates("PairKey").drop(columns=["PairKey"])

top_pairs = corr_pairs.sort_values(by="AbsCorrelation", ascending=False).head(10)

st.dataframe(top_pairs)


st.subheader("Summary")

top_pair = top_pairs.iloc[0]

st.markdown(f"""
- **Number of Stocks:** {len(selected_tickers)}
- **Time Range:** {start_date} to {end_date}
- **Strongest Correlation:** {top_pair['Stock1']} & {top_pair['Stock2']} ({top_pair['Correlation']:.2f})
- **Network Edges:** {G.number_of_edges()}
""")