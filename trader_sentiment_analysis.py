"""
Trader Performance vs Market Sentiment Analysis
=================================================
Datasets:
  1. Bitcoin Fear & Greed Index (date, classification)
  2. Hyperliquid historical trader data (account, coin, price, size, side,
     direction, closed PnL, fees, timestamps, etc.)

Goal: explore the relationship between trader performance and market
sentiment, surface patterns, and derive insights for smarter trading
strategies.

Run: python3 trader_sentiment_analysis.py
Outputs: prints summary tables to stdout and saves charts to ./charts/
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
COLORS = ['#8B0000', '#D2691E', '#808080', '#228B22', '#006400']


def load_and_merge(trader_path: str, sentiment_path: str) -> pd.DataFrame:
    """Load both datasets and merge on calendar date."""
    trades = pd.read_csv(trader_path)
    sentiment = pd.read_csv(sentiment_path)

    trades['date'] = pd.to_datetime(
        trades['Timestamp IST'], format='%d-%m-%Y %H:%M'
    ).dt.date
    sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date

    merged = trades.merge(
        sentiment[['date', 'classification', 'value']], on='date', how='left'
    )
    return merged.dropna(subset=['classification'])


def performance_by_sentiment(merged: pd.DataFrame) -> pd.DataFrame:
    """Win rate, avg/median/total PnL, avg trade size, per sentiment bucket.
    Only rows with a nonzero Closed PnL represent a realized (closed) trade.
    """
    closed = merged[merged['Closed PnL'] != 0].copy()
    closed['win'] = closed['Closed PnL'] > 0

    summary = closed.groupby('classification').agg(
        closed_trades=('Closed PnL', 'count'),
        total_pnl=('Closed PnL', 'sum'),
        avg_pnl=('Closed PnL', 'mean'),
        median_pnl=('Closed PnL', 'median'),
        win_rate=('win', 'mean'),
        avg_size_usd=('Size USD', 'mean'),
    ).reindex(SENTIMENT_ORDER).round(2)
    return summary


def long_short_bias(merged: pd.DataFrame) -> pd.DataFrame:
    """Percentage of newly opened positions that are long vs short, by sentiment."""
    opens = merged[merged['Direction'].isin(['Open Long', 'Open Short'])]
    bias = opens.groupby(['classification', 'Direction']).size().unstack(fill_value=0)
    bias = bias.reindex(SENTIMENT_ORDER)
    bias['long_pct'] = (
        bias.get('Open Long', 0)
        / (bias.get('Open Long', 0) + bias.get('Open Short', 0)) * 100
    ).round(1)
    return bias


def account_level_spread(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-account total PnL and win rate, to show how concentrated performance is."""
    closed = merged[merged['Closed PnL'] != 0].copy()
    acct = closed.groupby('Account').agg(
        trades=('Closed PnL', 'count'),
        total_pnl=('Closed PnL', 'sum'),
        win_rate=('Closed PnL', lambda x: (x > 0).mean()),
    ).round(2)
    return acct.sort_values('total_pnl', ascending=False)


def make_charts(merged: pd.DataFrame, by_sent: pd.DataFrame, bias: pd.DataFrame, outdir='charts'):
    import os
    os.makedirs(outdir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(SENTIMENT_ORDER, by_sent['avg_pnl'], color=COLORS)
    axes[0].set_title('Average Closed PnL per Trade by Sentiment')
    axes[0].set_ylabel('Avg PnL (USD)')
    axes[0].tick_params(axis='x', rotation=30)

    axes[1].bar(SENTIMENT_ORDER, by_sent['win_rate'] * 100, color=COLORS)
    axes[1].set_title('Win Rate by Sentiment')
    axes[1].set_ylabel('Win Rate (%)')
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart1_pnl_winrate.png', dpi=150)
    plt.close()

    bias_pct = bias[['Open Long', 'Open Short']].div(
        bias[['Open Long', 'Open Short']].sum(axis=1), axis=0
    ) * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bias_pct.plot(kind='bar', stacked=True, ax=ax, color=['#228B22', '#B22222'])
    ax.set_title('Long vs Short Position Openings by Sentiment')
    ax.set_ylabel('% of Opened Positions')
    ax.legend(['Long', 'Short'])
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart2_long_short_bias.png', dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(SENTIMENT_ORDER, by_sent['total_pnl'] / 1000, color=COLORS)
    ax.set_title('Total Closed PnL by Sentiment Regime')
    ax.set_ylabel('Total PnL (USD, thousands)')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart3_total_pnl.png', dpi=150)
    plt.close()


if __name__ == '__main__':
    merged = load_and_merge('historical_data.csv', 'fear_greed_index.csv')

    by_sent = performance_by_sentiment(merged)
    print("=== Performance by Sentiment ===")
    print(by_sent, "\n")

    bias = long_short_bias(merged)
    print("=== Long/Short Bias by Sentiment ===")
    print(bias, "\n")

    acct = account_level_spread(merged)
    print("=== Account-Level PnL Spread (top 5) ===")
    print(acct.head(5), "\n")
    print(f"Profitable accounts: {(acct['total_pnl'] > 0).sum()} / {len(acct)}\n")

    make_charts(merged, by_sent, bias)
    print("Charts saved to ./charts/")
