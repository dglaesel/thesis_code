#!/usr/bin/env python3
"""
Research-based transaction cost analysis for equity/ETF pairs trading.

Computes realistic all-in transaction costs (c) per pair based on:
  - Commission: IB tiered ($0.005/share min $1) or zero-commission (Schwab/Fidelity)
  - Bid-ask half-spread: ETFs ~$0.01, large-cap stocks $0.01-0.03
  - Slippage: ~0.5-1 bps for liquid names (100-1000 shares)
  - SEC fee: ~$8 per $1M sold (negligible)
  - Margin interest: Reg-T 50%, ~5-7% on borrowed amount
  - Short borrow cost: general collateral ~0.3%/yr for liquid ETFs/stocks

Methodology matches petroleum (realistic_petroleum_transaction_costs_prompt.md):
  c = (commission + half_spread + slippage) / notional_per_trade

Usage:
    python scripts/equities_transaction_costs.py [--out-dir results/equities]
"""
from __future__ import annotations
import argparse, json, os


# ---------------------------------------------------------------------------
# Cost components (per share or per dollar)
# ---------------------------------------------------------------------------
COSTS = {
    "ETF": {
        "commission_per_share": 0.005,  # IB tiered (conservative; Schwab is $0)
        "half_spread_per_share": 0.01,  # ~1 cent for liquid ETFs
        "slippage_bps": 0.5,            # 0.5 bps
        "short_borrow_annual_pct": 0.3, # general collateral
    },
    "stock_large": {
        "commission_per_share": 0.005,
        "half_spread_per_share": 0.015, # 1-2 cents
        "slippage_bps": 1.0,
        "short_borrow_annual_pct": 0.3,
    },
}

# Shared costs
SEC_FEE_PER_MILLION = 8.0  # ~$8 per $1M sold
MARGIN_RATE_ANNUAL = 0.06  # 6% margin interest (IB benchmark)
REG_T_MARGIN = 0.50        # 50% initial margin

# Pair classification
PAIR_TYPES = {
    "XLE_VDE": "ETF", "XLF_VFH": "ETF", "QQQ_XLK": "ETF", "SPY_IVV": "ETF",
    "KO_PEP": "stock_large", "V_MA": "stock_large", "XOM_CVX": "stock_large",
}

# Approximate recent prices (for per-share -> per-dollar conversion)
APPROX_PRICES = {
    "XLE": 90, "VDE": 120, "XLF": 45, "VFH": 120,
    "QQQ": 500, "XLK": 230, "SPY": 590, "IVV": 590,
    "KO": 60, "PEP": 170, "V": 290, "MA": 500,
    "XOM": 110, "CVX": 155,
}

# Pair definitions
PAIRS = {
    "XLE_VDE": ("XLE", "VDE"),
    "XLF_VFH": ("XLF", "VFH"),
    "QQQ_XLK": ("QQQ", "XLK"),
    "SPY_IVV": ("SPY", "IVV"),
    "KO_PEP":  ("KO", "PEP"),
    "V_MA":    ("V", "MA"),
    "XOM_CVX": ("XOM", "CVX"),
}

PETROLEUM_C = 0.00015  # reference from historical study


# ---------------------------------------------------------------------------
# Cost computation
# ---------------------------------------------------------------------------
def compute_pair_costs(pair_name: str) -> dict:
    """Compute all-in transaction cost for a single pair.

    Returns
    -------
    dict with full cost breakdown per leg and combined c parameter.
    """
    ticker_a, ticker_b = PAIRS[pair_name]
    pair_type = PAIR_TYPES[pair_name]
    cost_params = COSTS[pair_type]

    price_a = APPROX_PRICES[ticker_a]
    price_b = APPROX_PRICES[ticker_b]

    legs = {}
    for ticker, price in [(ticker_a, price_a), (ticker_b, price_b)]:
        # Per-share costs -> per-dollar
        comm_per_dollar = cost_params["commission_per_share"] / price
        spread_per_dollar = cost_params["half_spread_per_share"] / price
        slippage_per_dollar = cost_params["slippage_bps"] * 1e-4

        # SEC fee (only on sells, ~half the trades)
        sec_per_dollar = 0.5 * SEC_FEE_PER_MILLION / 1e6

        # Total per-trade per-dollar cost for this leg
        total_per_dollar = comm_per_dollar + spread_per_dollar + slippage_per_dollar + sec_per_dollar

        legs[ticker] = {
            "price": price,
            "commission_per_dollar": round(comm_per_dollar, 8),
            "half_spread_per_dollar": round(spread_per_dollar, 8),
            "slippage_per_dollar": round(slippage_per_dollar, 8),
            "sec_fee_per_dollar": round(sec_per_dollar, 8),
            "total_per_dollar": round(total_per_dollar, 8),
        }

    # Combined c for the pair: sum of both legs (each trade involves both)
    c_per_trade = legs[ticker_a]["total_per_dollar"] + legs[ticker_b]["total_per_dollar"]

    # Holding costs (annualized, convert to daily)
    trading_days_per_year = 252

    # Margin interest: on 100% notional at REG_T leverage
    # In a pairs trade, you are long one leg, short the other.
    # Long leg: margin = REG_T * notional at MARGIN_RATE
    # Short leg: collateral requirement similar, short rebate offsets partially
    margin_drag_annual = MARGIN_RATE_ANNUAL * REG_T_MARGIN  # on each leg
    margin_drag_daily = margin_drag_annual / trading_days_per_year

    # Short borrow cost
    short_borrow_annual = cost_params["short_borrow_annual_pct"] / 100.0
    short_borrow_daily = short_borrow_annual / trading_days_per_year

    # Total daily holding cost per dollar (both legs)
    holding_cost_daily = margin_drag_daily + short_borrow_daily

    result = {
        "pair": pair_name,
        "pair_type": pair_type,
        "tickers": [ticker_a, ticker_b],
        "legs": legs,
        "c_per_trade": round(c_per_trade, 7),
        "c_per_trade_bps": round(c_per_trade * 1e4, 2),
        "margin_drag_daily": round(margin_drag_daily, 8),
        "short_borrow_daily": round(short_borrow_daily, 8),
        "holding_cost_daily": round(holding_cost_daily, 8),
        "holding_cost_annual_pct": round(
            (margin_drag_daily + short_borrow_daily) * trading_days_per_year * 100, 3
        ),
        "comparison_petroleum_c": PETROLEUM_C,
        "ratio_to_petroleum": round(c_per_trade / PETROLEUM_C, 2) if PETROLEUM_C > 0 else None,
    }

    return result


def compute_all_costs() -> dict:
    """Compute transaction costs for all pairs."""
    all_costs = {}
    for pair_name in PAIRS:
        all_costs[pair_name] = compute_pair_costs(pair_name)
    return all_costs


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def print_report(all_costs: dict):
    """Print formatted transaction cost report."""
    print("\n" + "=" * 80)
    print("TRANSACTION COST ANALYSIS: EQUITY/ETF PAIRS")
    print("=" * 80)

    print("\n--- Methodology ---")
    print("  Commission:    IB tiered ($0.005/share, min $1)")
    print("  Half-spread:   ETFs ~$0.01, large-cap stocks ~$0.015/share")
    print("  Slippage:      ETFs 0.5 bps, stocks 1.0 bps")
    print(f"  SEC fee:       ~${SEC_FEE_PER_MILLION}/million sold (negligible)")
    print(f"  Margin rate:   {MARGIN_RATE_ANNUAL*100:.0f}% annual (Reg-T {REG_T_MARGIN*100:.0f}%)")
    print(f"  Short borrow:  GC rate, ETFs/large-cap ~0.3%/yr")
    print(f"\n  Reference:     petroleum c = {PETROLEUM_C:.5f} ({PETROLEUM_C*1e4:.1f} bps)")

    print(f"\n{'Pair':12s} {'Type':12s} {'c (per-$)':>12s} {'c (bps)':>8s} "
          f"{'Hold/yr':>8s} {'vs Petro':>9s}")
    print("-" * 80)

    for pair_name in PAIRS:
        r = all_costs[pair_name]
        print(f"{r['pair']:12s} {r['pair_type']:12s} "
              f"{r['c_per_trade']:12.7f} {r['c_per_trade_bps']:8.2f} "
              f"{r['holding_cost_annual_pct']:7.2f}% "
              f"{r['ratio_to_petroleum']:8.1f}x")

    print("-" * 80)

    # Per-leg detail
    print("\n--- Per-Leg Breakdown (per-dollar cost) ---")
    print(f"{'Ticker':8s} {'Price':>7s} {'Comm':>10s} {'Spread':>10s} "
          f"{'Slip':>10s} {'SEC':>10s} {'Total':>10s}")
    print("-" * 80)

    printed = set()
    for pair_name in PAIRS:
        r = all_costs[pair_name]
        for ticker in r["tickers"]:
            if ticker in printed:
                continue
            printed.add(ticker)
            leg = r["legs"][ticker]
            print(f"{ticker:8s} ${leg['price']:>5d}  "
                  f"{leg['commission_per_dollar']:10.6f} "
                  f"{leg['half_spread_per_dollar']:10.6f} "
                  f"{leg['slippage_per_dollar']:10.6f} "
                  f"{leg['sec_fee_per_dollar']:10.6f} "
                  f"{leg['total_per_dollar']:10.6f}")

    print("-" * 80)

    # Key observations
    c_values = [all_costs[p]["c_per_trade"] for p in PAIRS]
    print(f"\n--- Summary ---")
    print(f"  Min c:    {min(c_values):.7f} ({min(c_values)*1e4:.2f} bps)")
    print(f"  Max c:    {max(c_values):.7f} ({max(c_values)*1e4:.2f} bps)")
    print(f"  Mean c:   {sum(c_values)/len(c_values):.7f} "
          f"({sum(c_values)/len(c_values)*1e4:.2f} bps)")
    print(f"  Petroleum:{PETROLEUM_C:.7f} ({PETROLEUM_C*1e4:.2f} bps)")
    print(f"\n  Equity pairs are {sum(c_values)/len(c_values)/PETROLEUM_C:.0f}x "
          f"more expensive than petroleum on average.")
    print(f"  However, equities have lower capital requirements and ")
    print(f"  simpler execution (no contract rolls, no physical delivery).")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Transaction cost analysis for equity/ETF pairs trading."
    )
    parser.add_argument(
        "--out-dir", default="results/equities",
        help="Output directory (default: results/equities)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    all_costs = compute_all_costs()

    # Print report
    print_report(all_costs)

    # Save JSON
    out_path = os.path.join(args.out_dir, "transaction_cost_analysis.json")
    with open(out_path, "w") as f:
        json.dump(all_costs, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
