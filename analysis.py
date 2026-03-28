"""
============================================================
  Trader Behavior & Market Sentiment Analysis
  Hyperliquid Historical Data + Bitcoin Fear & Greed Index
  Author: Data Science Assignment Submission
============================================================
"""

# ─────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings, os

warnings.filterwarnings('ignore')

# ── Output folder for all charts ──────────────
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# ── Plot style ────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({"figure.dpi": 130, "figure.facecolor": "#0f1117",
                     "axes.facecolor": "#1a1d27", "axes.labelcolor": "white",
                     "xtick.color": "white", "ytick.color": "white",
                     "text.color": "white", "grid.color": "#2e3140",
                     "axes.titlesize": 13, "axes.titleweight": "bold"})

SENTIMENT_PALETTE = {
    "Extreme Fear": "#e74c3c",
    "Fear":         "#e67e22",
    "Neutral":      "#95a5a6",
    "Greed":        "#2ecc71",
    "Extreme Greed":"#1abc9c"
}
SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  Saved → {path}")


# ─────────────────────────────────────────────
# 1. DATA LOADING & CLEANING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 1 — DATA LOADING & CLEANING")
print("="*60)

# ── 1a. Fear & Greed Index ────────────────────
fg = pd.read_csv("data/fear_greed_index.csv")
fg["date"] = pd.to_datetime(fg["date"])
fg = fg[["date", "value", "classification"]].rename(
    columns={"value": "fg_value", "classification": "sentiment"}
)
fg["sentiment_score"] = fg["sentiment"].map({
    "Extreme Fear": 1, "Fear": 2, "Neutral": 3,
    "Greed": 4, "Extreme Greed": 5
})
fg["is_greed"] = fg["sentiment"].isin(["Greed", "Extreme Greed"]).astype(int)
print(f"  Fear/Greed records : {len(fg):,}")
print(f"  Date range         : {fg['date'].min().date()} → {fg['date'].max().date()}")

# ── 1b. Historical Trader Data ────────────────
trades = pd.read_csv("data/historical_data.csv")

# Parse the IST timestamp (format: DD-MM-YYYY HH:MM)
trades["datetime"] = pd.to_datetime(
    trades["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce"
)
trades["date"] = trades["datetime"].dt.normalize()

# Rename columns to snake_case for convenience
trades.rename(columns={
    "Account":         "account",
    "Coin":            "coin",
    "Execution Price": "exec_price",
    "Size Tokens":     "size_tokens",
    "Size USD":        "size_usd",
    "Side":            "side",
    "Start Position":  "start_position",
    "Direction":       "direction",
    "Closed PnL":      "closed_pnl",
    "Fee":             "fee",
    "Crossed":         "crossed",
    "Order ID":        "order_id",
    "Trade ID":        "trade_id",
    "Transaction Hash":"tx_hash"
}, inplace=True)

# Drop rows with unparseable dates
trades.dropna(subset=["datetime"], inplace=True)

# Net PnL after fees
trades["net_pnl"] = trades["closed_pnl"] - trades["fee"]

# Infer leverage from position size / start_position
# leverage ≈ size_usd / (start_position * exec_price) — approximate
trades["leverage"] = np.where(
    trades["start_position"] > 0,
    (trades["size_tokens"] / trades["start_position"]).clip(1, 200),
    1.0
)

print(f"  Trader records     : {len(trades):,}")
print(f"  Unique accounts    : {trades['account'].nunique():,}")
print(f"  Unique coins       : {trades['coin'].nunique():,}")
print(f"  Date range         : {trades['date'].min().date()} → {trades['date'].max().date()}")
print(f"  Null datetime rows : {trades['datetime'].isna().sum()}")


# ─────────────────────────────────────────────
# 2. MERGE DATASETS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2 — MERGING ON DATE")
print("="*60)

merged = trades.merge(fg, on="date", how="left")
merged.dropna(subset=["sentiment"], inplace=True)

print(f"  Merged records     : {len(merged):,}")
print(f"  Sentiment coverage : {merged['sentiment'].notna().mean()*100:.1f}%")
print(f"  Sentiment dist:\n{merged['sentiment'].value_counts()}")


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3 — FEATURE ENGINEERING")
print("="*60)

# ── 3a. Daily PnL per trader ──────────────────
daily = (
    merged.groupby(["account", "date", "sentiment", "sentiment_score",
                    "is_greed", "fg_value"])
    .agg(
        daily_pnl   = ("net_pnl",    "sum"),
        trade_count = ("order_id",   "count"),
        avg_size_usd= ("size_usd",   "mean"),
        avg_leverage= ("leverage",   "mean"),
        total_fee   = ("fee",        "sum"),
    )
    .reset_index()
)

# Win = day with positive net_pnl
daily["is_win"] = (daily["daily_pnl"] > 0).astype(int)

# ── 3b. Trader-level aggregate stats ─────────
trader_stats = (
    daily.groupby("account")
    .agg(
        total_pnl       = ("daily_pnl",    "sum"),
        avg_daily_pnl   = ("daily_pnl",    "mean"),
        trade_days      = ("date",         "nunique"),
        total_trades    = ("trade_count",  "sum"),
        win_days        = ("is_win",       "sum"),
        avg_size_usd    = ("avg_size_usd", "mean"),
        avg_leverage    = ("avg_leverage", "mean"),
        total_fee       = ("total_fee",    "sum"),
    )
    .reset_index()
)

trader_stats["win_rate"]   = trader_stats["win_days"] / trader_stats["trade_days"]
trader_stats["avg_trades_per_day"] = trader_stats["total_trades"] / trader_stats["trade_days"]
trader_stats["profitable"] = (trader_stats["total_pnl"] > 0).astype(int)

# ── 3c. Tier labels ───────────────────────────
pnl_q = trader_stats["total_pnl"].quantile([0.25, 0.75])
def tier(x):
    if x >= pnl_q[0.75]: return "Top"
    if x <= pnl_q[0.25]: return "Bottom"
    return "Mid"
trader_stats["tier"] = trader_stats["total_pnl"].apply(tier)

print(f"  Trader stats rows  : {len(trader_stats):,}")
print(f"  Profitable traders : {trader_stats['profitable'].sum():,} / {len(trader_stats):,}")
print(f"\n  Trader tier distribution:\n{trader_stats['tier'].value_counts()}")


# ─────────────────────────────────────────────
# 4. EDA — CHARTS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 4 — EDA VISUALIZATIONS")
print("="*60)

# ── Chart 1: Sentiment distribution over time ─
print("  [1/10] Sentiment over time …")
daily_sentiment = fg[fg["date"] >= "2024-01-01"].copy()
fig, ax = plt.subplots(figsize=(14, 4))
for s in SENTIMENT_ORDER:
    mask = daily_sentiment["sentiment"] == s
    ax.bar(daily_sentiment.loc[mask, "date"],
           daily_sentiment.loc[mask, "fg_value"],
           color=SENTIMENT_PALETTE[s], label=s, width=1.2, alpha=0.9)
ax.set_title("Bitcoin Fear & Greed Index — 2024")
ax.set_xlabel("Date"); ax.set_ylabel("FG Score (0–100)")
ax.legend(loc="upper left", fontsize=8)
save(fig, "01_sentiment_over_time.png")

# ── Chart 2: PnL Distribution ─────────────────
print("  [2/10] PnL distribution …")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
clipped = trader_stats["total_pnl"].clip(-20000, 50000)
axes[0].hist(clipped, bins=60, color="#3498db", edgecolor="none", alpha=0.85)
axes[0].axvline(0, color="red", lw=1.5, linestyle="--", label="Break-even")
axes[0].set_title("Total PnL Distribution (clipped)")
axes[0].set_xlabel("Total PnL (USD)"); axes[0].set_ylabel("# Traders")
axes[0].legend()

axes[1].hist(trader_stats["win_rate"].dropna(), bins=40,
             color="#e74c3c", edgecolor="none", alpha=0.85)
axes[1].axvline(0.5, color="white", lw=1.5, linestyle="--", label="50% win rate")
axes[1].set_title("Win Rate Distribution Across Traders")
axes[1].set_xlabel("Win Rate"); axes[1].set_ylabel("# Traders")
axes[1].legend()
fig.tight_layout()
save(fig, "02_pnl_winrate_distribution.png")

# ── Chart 3: Avg daily PnL by Sentiment ───────
print("  [3/10] PnL by sentiment …")
sent_pnl = (
    daily.groupby("sentiment")["daily_pnl"]
    .agg(["mean", "median", "std", "count"])
    .reindex(SENTIMENT_ORDER).reset_index()
)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = [SENTIMENT_PALETTE[s] for s in sent_pnl["sentiment"]]

bars = axes[0].bar(sent_pnl["sentiment"], sent_pnl["mean"], color=colors,
                    edgecolor="none", alpha=0.9)
axes[0].axhline(0, color="white", lw=1, linestyle="--")
axes[0].set_title("Avg Daily PnL by Market Sentiment")
axes[0].set_ylabel("Avg Daily PnL (USD)")
axes[0].set_xlabel("Sentiment")
for bar, val in zip(bars, sent_pnl["mean"]):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"${val:.1f}", ha="center", va="bottom", fontsize=8, color="white")

axes[1].bar(sent_pnl["sentiment"], sent_pnl["median"], color=colors,
             edgecolor="none", alpha=0.9)
axes[1].axhline(0, color="white", lw=1, linestyle="--")
axes[1].set_title("Median Daily PnL by Market Sentiment")
axes[1].set_ylabel("Median Daily PnL (USD)")
axes[1].set_xlabel("Sentiment")
fig.tight_layout()
save(fig, "03_pnl_by_sentiment.png")

# ── Chart 4: Trade Frequency by Sentiment ─────
print("  [4/10] Trade frequency by sentiment …")
freq = daily.groupby("sentiment")["trade_count"].mean().reindex(SENTIMENT_ORDER)
fig, ax = plt.subplots(figsize=(10, 5))
colors = [SENTIMENT_PALETTE[s] for s in freq.index]
bars = ax.bar(freq.index, freq.values, color=colors, edgecolor="none", alpha=0.9)
ax.set_title("Avg Trades Per Trader-Day by Sentiment")
ax.set_ylabel("Avg Trade Count"); ax.set_xlabel("Sentiment")
for bar, val in zip(bars, freq.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{val:.2f}", ha="center", va="bottom", fontsize=9, color="white")
save(fig, "04_trade_frequency_by_sentiment.png")

# ── Chart 5: Leverage vs PnL (scatter) ────────
print("  [5/10] Leverage vs PnL …")
sample = trader_stats.sample(min(1000, len(trader_stats)), random_state=42)
fig, ax = plt.subplots(figsize=(10, 6))
scatter = ax.scatter(
    sample["avg_leverage"],
    sample["total_pnl"].clip(-50000, 100000),
    c=sample["win_rate"], cmap="RdYlGn",
    alpha=0.6, s=40, edgecolors="none"
)
cb = fig.colorbar(scatter, ax=ax)
cb.set_label("Win Rate", color="white")
cb.ax.yaxis.set_tick_params(color="white")
plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")
ax.axhline(0, color="white", lw=1, linestyle="--")
ax.set_title("Avg Leverage vs Total PnL (colored by Win Rate)")
ax.set_xlabel("Avg Leverage"); ax.set_ylabel("Total PnL (USD, clipped)")
save(fig, "05_leverage_vs_pnl.png")

# ── Chart 6: Box plot — PnL distribution by sentiment
print("  [6/10] PnL boxplot by sentiment …")
plot_data = daily[daily["daily_pnl"].between(-5000, 10000)].copy()
fig, ax = plt.subplots(figsize=(12, 6))
order_present = [s for s in SENTIMENT_ORDER if s in plot_data["sentiment"].unique()]
palette = {s: SENTIMENT_PALETTE[s] for s in order_present}
sns.boxplot(data=plot_data, x="sentiment", y="daily_pnl",
            order=order_present, palette=palette, ax=ax,
            flierprops=dict(markerfacecolor="white", markersize=2, alpha=0.3))
ax.axhline(0, color="white", lw=1, linestyle="--")
ax.set_title("Daily PnL Distribution by Sentiment (clipped ±$5K / $10K)")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Daily PnL (USD)")
save(fig, "06_pnl_boxplot_sentiment.png")

# ── Chart 7: Win rate by sentiment ────────────
print("  [7/10] Win rate by sentiment …")
win_sent = daily.groupby("sentiment")["is_win"].mean().reindex(SENTIMENT_ORDER) * 100
fig, ax = plt.subplots(figsize=(10, 5))
colors = [SENTIMENT_PALETTE[s] for s in win_sent.index]
bars = ax.bar(win_sent.index, win_sent.values, color=colors, edgecolor="none", alpha=0.9)
ax.axhline(50, color="white", lw=1.5, linestyle="--", label="50% baseline")
ax.set_title("Average Win Rate (%) by Market Sentiment")
ax.set_ylabel("Win Rate (%)"); ax.set_xlabel("Sentiment")
ax.set_ylim(0, 100)
for bar, val in zip(bars, win_sent.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=9, color="white")
ax.legend()
save(fig, "07_winrate_by_sentiment.png")

# ── Chart 8: Top 10 vs Bottom 10 traders ──────
print("  [8/10] Top vs Bottom traders …")
top10    = trader_stats.nlargest(10, "total_pnl")
bottom10 = trader_stats.nsmallest(10, "total_pnl")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

def short_addr(addr):
    return addr[:6] + "…" + addr[-4:]

axes[0].barh(top10["account"].apply(short_addr), top10["total_pnl"],
              color="#2ecc71", edgecolor="none")
axes[0].set_title("Top 10 Traders by Total PnL")
axes[0].set_xlabel("Total PnL (USD)")

axes[1].barh(bottom10["account"].apply(short_addr), bottom10["total_pnl"],
              color="#e74c3c", edgecolor="none")
axes[1].set_title("Bottom 10 Traders by Total PnL")
axes[1].set_xlabel("Total PnL (USD)")
fig.tight_layout()
save(fig, "08_top_bottom_traders.png")

# ── Chart 9: Sentiment-wise avg leverage ──────
print("  [9/10] Leverage by sentiment …")
lev_sent = daily.groupby("sentiment")["avg_leverage"].mean().reindex(SENTIMENT_ORDER)
fig, ax = plt.subplots(figsize=(10, 5))
colors = [SENTIMENT_PALETTE[s] for s in lev_sent.index]
bars = ax.bar(lev_sent.index, lev_sent.values, color=colors, edgecolor="none", alpha=0.9)
ax.set_title("Average Leverage Used by Market Sentiment")
ax.set_ylabel("Avg Leverage"); ax.set_xlabel("Sentiment")
for bar, val in zip(bars, lev_sent.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{val:.1f}x", ha="center", va="bottom", fontsize=9, color="white")
save(fig, "09_leverage_by_sentiment.png")

# ── Chart 10: Cumulative PnL of top 5 traders over time ──
print("  [10/10] Cumulative PnL for top 5 traders …")
top5 = trader_stats.nlargest(5, "total_pnl")["account"].tolist()
top5_data = merged[merged["account"].isin(top5)].copy()
top5_daily = (
    top5_data.groupby(["account", "date"])["net_pnl"]
    .sum().reset_index().sort_values("date")
)
top5_daily["cum_pnl"] = top5_daily.groupby("account")["net_pnl"].cumsum()

fig, ax = plt.subplots(figsize=(14, 6))
colors_top5 = ["#3498db","#e74c3c","#2ecc71","#f39c12","#9b59b6"]
for i, acc in enumerate(top5):
    d = top5_daily[top5_daily["account"] == acc]
    ax.plot(d["date"], d["cum_pnl"], label=acc[:6]+"…"+acc[-4:],
            color=colors_top5[i], lw=1.8)
ax.axhline(0, color="white", lw=1, linestyle="--")
ax.set_title("Cumulative PnL — Top 5 Traders (2024)")
ax.set_xlabel("Date"); ax.set_ylabel("Cumulative PnL (USD)")
ax.legend(fontsize=8)
save(fig, "10_cumulative_pnl_top5.png")


# ─────────────────────────────────────────────
# 5. KEY ANALYSIS — ANSWERING ASSIGNMENT Qs
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 5 — KEY ANALYSIS")
print("="*60)

# Q1: Fear vs Greed performance
fear_mask  = daily["is_greed"] == 0
greed_mask = daily["is_greed"] == 1
fear_pnl   = daily.loc[fear_mask,  "daily_pnl"].mean()
greed_pnl  = daily.loc[greed_mask, "daily_pnl"].mean()
fear_wr    = daily.loc[fear_mask,  "is_win"].mean() * 100
greed_wr   = daily.loc[greed_mask, "is_win"].mean() * 100

print(f"\n  Q1 — Fear vs Greed performance")
print(f"     Avg daily PnL  — Fear: ${fear_pnl:.2f}  |  Greed: ${greed_pnl:.2f}")
print(f"     Win Rate       — Fear: {fear_wr:.1f}%    |  Greed: {greed_wr:.1f}%")

# Q2: Does leverage increase profits?
lev_bins = pd.cut(trader_stats["avg_leverage"],
                  bins=[0, 2, 5, 10, 20, 1000],
                  labels=["1-2x","2-5x","5-10x","10-20x","20x+"])
lev_analysis = trader_stats.groupby(lev_bins, observed=True)["total_pnl"].agg(["mean","median","count"])
print(f"\n  Q2 — Leverage vs Profitability")
print(lev_analysis.to_string())

# Q3: Consistent profitable traders
consistent = trader_stats[
    (trader_stats["win_rate"] >= 0.55) &
    (trader_stats["trade_days"] >= 10) &
    (trader_stats["total_pnl"] > 0)
]
print(f"\n  Q3 — Consistently profitable traders (≥55% win rate, ≥10 days, PnL>0)")
print(f"     Count: {len(consistent):,} / {len(trader_stats):,} total traders")
print(f"     Avg PnL: ${consistent['total_pnl'].mean():,.0f}")
print(f"     Avg Win Rate: {consistent['win_rate'].mean():.1%}")

# Q4: Sentiment → Trade frequency
freq_q4 = daily.groupby("is_greed")["trade_count"].mean()
print(f"\n  Q4 — Sentiment → Trade Frequency")
print(f"     Avg trades/day — Fear: {freq_q4.get(0, 0):.2f}  |  Greed: {freq_q4.get(1, 0):.2f}")


# ─────────────────────────────────────────────
# 6. ADVANCED — TRADER CLUSTERING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 6 — TRADER CLUSTERING (K-Means)")
print("="*60)

cluster_features = ["avg_daily_pnl", "win_rate", "avg_leverage",
                    "avg_size_usd", "avg_trades_per_day"]
cluster_df = trader_stats[cluster_features].dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_df)

# Elbow test quickly (3 clusters chosen for interpretability)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
trader_stats.loc[cluster_df.index, "cluster"] = kmeans.fit_predict(X_scaled)
trader_stats["cluster"] = trader_stats["cluster"].fillna(-1).astype(int)

# Cluster profiles
cluster_profile = trader_stats.groupby("cluster")[
    cluster_features + ["total_pnl"]
].mean().round(2)
print("\n  Cluster Profiles:")
print(cluster_profile.to_string())

# PCA for 2D plot
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
fig, ax = plt.subplots(figsize=(10, 7))
cluster_colors = {0:"#3498db", 1:"#e74c3c", 2:"#2ecc71", -1:"#7f8c8d"}
cluster_labels = {0:"Conservative", 1:"High-Risk", 2:"Balanced", -1:"Unknown"}
for c, color in cluster_colors.items():
    mask = trader_stats.loc[cluster_df.index, "cluster"] == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=color, label=cluster_labels.get(c, str(c)),
               alpha=0.55, s=30, edgecolors="none")
ax.set_title("Trader Clusters (PCA 2D Projection)")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.legend()
save(fig, "11_trader_clusters.png")


# ─────────────────────────────────────────────
# 7. SUMMARY STATS TABLE
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 7 — SUMMARY TABLE EXPORT")
print("="*60)

summary_sent = (
    daily.groupby("sentiment")
    .agg(
        avg_daily_pnl    = ("daily_pnl",    "mean"),
        median_daily_pnl = ("daily_pnl",    "median"),
        avg_win_rate     = ("is_win",        "mean"),
        avg_trade_count  = ("trade_count",   "mean"),
        avg_leverage     = ("avg_leverage",  "mean"),
        n_records        = ("daily_pnl",     "count"),
    )
    .reindex(SENTIMENT_ORDER)
    .round(3)
    .reset_index()
)
summary_sent.to_csv(os.path.join(OUT, "sentiment_performance_summary.csv"), index=False)
trader_stats.to_csv(os.path.join(OUT, "trader_stats.csv"), index=False)

print("  ✓  sentiment_performance_summary.csv")
print("  ✓  trader_stats.csv")
print("\n  Sentiment performance summary:")
print(summary_sent.to_string(index=False))

print("\n" + "="*60)
print("  ALL DONE — check the 'outputs/' folder")
print("="*60)
