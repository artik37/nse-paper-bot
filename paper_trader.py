import time
import csv
import os
from datetime import datetime, time as dtime
import pytz
import yfinance as yf
import pandas as pd
import numpy as np

# --- STRATEGY & RISK CONFIGURATION (₹50,000 VIRTUAL CAPITAL PER STRATEGY) ---
INDEX_TICKER = "^NSEI"  # NIFTY 50 Index used as broad market regime filter
TICKERS = [
    "BAJFINANCE.NS", "BHARTIARTL.NS", "RELIANCE.NS",
    "AXISBANK.NS", "SBIN.NS", "LT.NS", "ICICIBANK.NS"
]
STRATEGIES = ["S1_30M_TWOWAY", "S2_30M_COILED_PDH", "S3_30M_RETEST"]

PAPER_CAPITAL = 50000.0       # ₹50,000 virtual capital per strategy
RISK_PER_TRADE_PCT = 0.01     # Max ₹500 risk per trade (1%)
MAX_DAILY_LOSS_PCT = 0.02     # Kill-switch at -₹1,000 daily loss per strategy (2%)
MAX_TRADES_PER_DAY = 3
INTRADAY_LEVERAGE = 4.0
COST_PCT = 0.0007             # Simulated 0.07% round-trip Indian taxes & slippage
LOG_FILE = "paper_trades_log.csv"
IST = pytz.timezone("Asia/Kolkata")


def now_ist():
    return datetime.now(IST)


def init_csv():
    """Creates CSV with Strategy and Side columns if missing, or upgrades header safely."""
    expected_header = [
        "Date", "Strategy", "Stock", "Side", "EntryTime", "EntryPrice",
        "StopLoss", "Target", "Qty", "ExitTime", "ExitPrice", "Reason", "NetPnL"
    ]
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(expected_header)
    else:
        with open(LOG_FILE, mode="r", newline="") as f:
            first_line = f.readline().strip()
        if first_line and "Strategy" not in first_line:
            backup_name = f"paper_trades_v1_backup_{now_ist().strftime('%Y%m%d_%H%M%S')}.csv"
            os.rename(LOG_FILE, backup_name)
            print(f"[INFO] Backed up old V1 log to {backup_name} and initialized V3 multi-strategy log.")
            with open(LOG_FILE, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(expected_header)


def log_trade(row):
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def get_opening_ranges_and_context():
    """Fetches 30-min Opening Range (09:15-09:45 AM), 14-period ATR, Overnight Gap, and Prior Day High/Low."""
    all_symbols = [INDEX_TICKER] + TICKERS
    today = now_ist().date()

    for attempt in range(1, 5):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Attempt {attempt}/4: Fetching 30-min ORB, ATR & Prior-Day Levels...")
        data = yf.download(all_symbols, period="5d", interval="15m", group_by="ticker", progress=False)
        setups = {}
        nifty_orb = None

        # 1. NIFTY 50 30-Minute Opening Range
        if INDEX_TICKER in data:
            nifty_df = data[INDEX_TICKER].dropna().copy()
            if not nifty_df.empty:
                nifty_df.index = nifty_df.index.tz_convert("Asia/Kolkata")
                nifty_orb_candles = nifty_df[nifty_df.index.date == today].between_time("09:15", "09:30")
                if len(nifty_orb_candles) >= 2:
                    nifty_orb = {
                        "open": float(nifty_orb_candles["Open"].iloc[0]),
                        "high": float(nifty_orb_candles["High"].max()),
                        "low": float(nifty_orb_candles["Low"].min())
                    }

        # 2. Stock Opening Ranges, ATR, Gap %, and Prior Day High/Low
        for ticker in TICKERS:
            if ticker not in data:
                continue
            df = data[ticker].dropna().copy()
            if df.empty:
                continue
            df.index = df.index.tz_convert("Asia/Kolkata")

            tr = np.maximum(
                df["High"] - df["Low"],
                np.maximum(
                    abs(df["High"] - df["Close"].shift(1)),
                    abs(df["Low"] - df["Close"].shift(1))
                )
            )
            df["ATR"] = tr.rolling(14).mean()

            today_df = df[df.index.date == today]
            prev_df = df[df.index.date < today]
            orb_candles = today_df.between_time("09:15", "09:30")

            if len(orb_candles) < 2 or prev_df.empty or pd.isna(orb_candles["ATR"].iloc[-1]):
                continue

            last_prev_date = prev_df.index.date[-1]
            yesterday_df = prev_df[prev_df.index.date == last_prev_date]

            prev_close = float(yesterday_df["Close"].iloc[-1])
            pdh = float(yesterday_df["High"].max())
            pdl = float(yesterday_df["Low"].min())

            today_open = float(orb_candles["Open"].iloc[0])
            orb_high = float(orb_candles["High"].max())
            orb_low = float(orb_candles["Low"].min())
            orb_width = orb_high - orb_low
            gap_pct = abs(today_open - prev_close) / prev_close

            setups[ticker] = {
                "orb_high": orb_high,
                "orb_low": orb_low,
                "orb_width": orb_width,
                "orb_vol": float(orb_candles["Volume"].mean()),
                "atr": float(orb_candles["ATR"].iloc[-1]),
                "pdh": pdh,
                "pdl": pdl,
                "gap_pct": gap_pct
            }

        if setups:
            if nifty_orb:
                print(f"  NIFTY 50       | 30m High: {nifty_orb['high']:.2f} | 30m Low: {nifty_orb['low']:.2f}")
            for t, s in setups.items():
                print(
                    f"  {t:14s} | ORB: ₹{s['orb_low']:.2f}-₹{s['orb_high']:.2f} "
                    f"(W: ₹{s['orb_width']:.2f}) | ATR: ₹{s['atr']:.2f} | Gap: {s['gap_pct']*100:.2f}%"
                )
            return nifty_orb, setups

        print("9:15-9:45 AM candles not ready yet. Waiting 60 seconds before retry...")
        time.sleep(60)

    return None, {}


def get_nifty_regime(nifty_orb):
    """Returns 'BULLISH', 'BEARISH', or 'NEUTRAL' based on NIFTY 50 vs its 30-min ORB."""
    if not nifty_orb:
        return "NEUTRAL"
    df = yf.download(INDEX_TICKER, period="1d", interval="15m", progress=False)
    if df.empty:
        return "NEUTRAL"
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    current_nifty = float(df["Close"].iloc[-1])
    if current_nifty > nifty_orb["high"] or (current_nifty >= nifty_orb["open"] and current_nifty > nifty_orb["low"]):
        return "BULLISH"
    elif current_nifty < nifty_orb["low"] or (current_nifty < nifty_orb["open"] and current_nifty < nifty_orb["high"]):
        return "BEARISH"
    return "NEUTRAL"


def fetch_all_snapshots(tickers):
    """Fetches latest intraday 15m data for all 7 stocks in a single batch call to prevent rate limits."""
    df_all = yf.download(tickers, period="1d", interval="15m", group_by="ticker", progress=False)
    snapshots = {}
    if df_all.empty:
        return snapshots

    for ticker in tickers:
        if ticker not in df_all:
            continue
        df = df_all[ticker].dropna().copy()
        if df.empty:
            continue
        df.index = df.index.tz_convert("Asia/Kolkata")

        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        vwap = (typical * df["Volume"]).cumsum() / df["Volume"].cumsum()
        latest = df.iloc[-1]

        snapshots[ticker] = {
            "price": float(latest["Close"]),
            "high": float(latest["High"]),
            "low": float(latest["Low"]),
            "volume": float(latest["Volume"]),
            "vwap": float(vwap.iloc[-1])
        }
    return snapshots


def calculate_qty(entry, sl):
    risk_per_share = abs(entry - sl)
    if risk_per_share <= 0:
        return 1
    risk_qty = int((PAPER_CAPITAL * RISK_PER_TRADE_PCT) / risk_per_share)
    max_qty = int(((PAPER_CAPITAL * INTRADAY_LEVERAGE) / 3) / entry)
    return max(1, min(risk_qty, max_qty))


def open_trade(state, strat, ticker, side, entry, sl, target, current_time):
    qty = calculate_qty(entry, sl)
    state[strat]["positions"][ticker] = {
        "side": side,
        "entry": entry,
        "sl": sl,
        "target": target,
        "qty": qty,
        "entry_time": current_time.strftime("%H:%M:%S"),
        "entry_dt": current_time
    }
    state[strat]["traded"].add(ticker)
    state[strat]["trades_taken"] += 1
    print(f"  [{strat}] {side} {ticker} | Qty: {qty} @ ₹{entry:.2f} | SL: ₹{sl:.2f} | Target: ₹{target:.2f}")


def run_paper_bot():
    init_csv()
    print("=== V3 MULTI-STRATEGY PARALLEL PAPER BOT (7 STOCKS | LONG & SHORT) ===")
    print(f"Strategies: {', '.join(STRATEGIES)}")
    print(f"Virtual Capital: ₹{PAPER_CAPITAL:.2f} per strategy | Logging to: {LOG_FILE}\n")

    if now_ist().time() < dtime(9, 10):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Too early (before 9:10 AM IST). Exiting cleanly.")
        return

    while now_ist().time() < dtime(9, 45):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Waiting for 9:45 AM (30-min Opening Range) to complete...")
        time.sleep(15)

    if now_ist().time() >= dtime(15, 15):
        print("Market is closed for today (past 3:15 PM IST). Will run automatically on the next trading morning.")
        return

    nifty_orb, setups = get_opening_ranges_and_context()
    if not setups:
        print("Could not fetch today's 9:15-9:45 AM candles (market holiday or data delay).")
        log_trade([now_ist().date(), "SYSTEM", "ALL", "-", "-", 0, 0, 0, 0, now_ist().strftime("%H:%M:%S"), 0, "NO_DATA_OR_HOLIDAY", 0.0])
        return

    # Independent state per strategy
    state = {
        s: {
            "positions": {},
            "traded": set(),
            "trades_taken": 0,
            "daily_pnl": 0.0
        }
        for s in STRATEGIES
    }

    # State tracker for S3_30M_RETEST (tracks initial breakout -> pullback -> 2nd confirmation)
    retest_tracker = {
        t: {"long_broke_dt": None, "long_pulled_back": False, "short_broke_dt": None, "short_pulled_back": False}
        for t in setups
    }

    while now_ist().time() < dtime(15, 15):
        current_time = now_ist()
        regime = get_nifty_regime(nifty_orb)
        snapshots = fetch_all_snapshots(list(setups.keys()))

        if not snapshots:
            time.sleep(30)
            continue

        # Update Retest State Machine for S3_30M_RETEST
        for ticker, info in setups.items():
            snap = snapshots.get(ticker)
            if not snap:
                continue
            rt = retest_tracker[ticker]
            buffer = info["orb_high"] * 0.0025  # 0.25% retest zone

            # Long retest tracking
            if rt["long_broke_dt"] is None and snap["price"] > info["orb_high"]:
                rt["long_broke_dt"] = current_time
            elif rt["long_broke_dt"] is not None and not rt["long_pulled_back"]:
                if (current_time - rt["long_broke_dt"]).total_seconds() <= 3600:
                    if (info["orb_low"] < snap["price"] <= info["orb_high"] + buffer):
                        rt["long_pulled_back"] = True

            # Short retest tracking
            if rt["short_broke_dt"] is None and snap["price"] < info["orb_low"]:
                rt["short_broke_dt"] = current_time
            elif rt["short_broke_dt"] is not None and not rt["short_pulled_back"]:
                if (current_time - rt["short_broke_dt"]).total_seconds() <= 3600:
                    if (info["orb_low"] - buffer <= snap["price"] < info["orb_high"]):
                        rt["short_pulled_back"] = True

        # Evaluate each strategy independently
        for strat in STRATEGIES:
            st = state[strat]

            # 1. Manage Open Positions
            for ticker, pos in list(st["positions"].items()):
                snap = snapshots.get(ticker)
                if not snap or (current_time - pos["entry_dt"]).total_seconds() < 45:
                    continue

                price = snap["price"]
                exit_reason = None

                if pos["side"] == "BUY":
                    if price <= pos["sl"]:
                        exit_reason = "SL"
                    elif price >= pos["target"]:
                        exit_reason = "Target"
                else:  # SHORT
                    if price >= pos["sl"]:
                        exit_reason = "SL"
                    elif price <= pos["target"]:
                        exit_reason = "Target"

                if exit_reason:
                    raw_pnl = (price - pos["entry"]) * pos["qty"] if pos["side"] == "BUY" else (pos["entry"] - price) * pos["qty"]
                    net_pnl = raw_pnl - (pos["entry"] * pos["qty"] * COST_PCT)
                    st["daily_pnl"] += net_pnl
                    print(f"  [{strat} EXIT - {exit_reason}] {pos['side']} {ticker} @ ₹{price:.2f} | Net P&L: ₹{net_pnl:.2f}")
                    log_trade([
                        current_time.date(), strat, ticker, pos["side"], pos["entry_time"],
                        round(pos["entry"], 2), round(pos["sl"], 2), round(pos["target"], 2),
                        pos["qty"], current_time.strftime("%H:%M:%S"), round(price, 2),
                        exit_reason, round(net_pnl, 2)
                    ])
                    del st["positions"][ticker]

            # 2. Check New Entries (Before 1:00 PM IST & above daily loss kill-switch)
            if st["daily_pnl"] <= -(PAPER_CAPITAL * MAX_DAILY_LOSS_PCT):
                continue
            if st["trades_taken"] >= MAX_TRADES_PER_DAY or current_time.hour >= 13:
                continue

            for ticker, info in setups.items():
                if st["trades_taken"] >= MAX_TRADES_PER_DAY or ticker in st["traded"]:
                    continue
                snap = snapshots.get(ticker)
                if not snap:
                    continue

                price = snap["price"]
                vol_ok = snap["volume"] > (info["orb_vol"] * 0.6)

                # --- STRATEGY 1: Direct 30-Min Two-Way ORB ---
                if strat == "S1_30M_TWOWAY":
                    if regime == "BULLISH" and price > info["orb_high"] and price > snap["vwap"] and vol_ok:
                        open_trade(state, strat, ticker, "BUY", price, price - 1.2 * info["atr"], price + 2.4 * info["atr"], current_time)
                    elif regime == "BEARISH" and price < info["orb_low"] and price < snap["vwap"] and vol_ok:
                        open_trade(state, strat, ticker, "SHORT", price, price + 1.2 * info["atr"], price - 2.4 * info["atr"], current_time)

                # --- STRATEGY 2: Coiled Range + Overnight Gap Filter + Prior-Day High/Low Room ---
                elif strat == "S2_30M_COILED_PDH":
                    coiled_ok = info["orb_width"] <= (1.5 * info["atr"])
                    gap_ok = info["gap_pct"] <= 0.015  # Skip >1.5% overnight gap exhaustion
                    if not (coiled_ok and gap_ok and vol_ok):
                        continue

                    if regime == "BULLISH" and price > info["orb_high"] and price > snap["vwap"]:
                        pdh_room_ok = (price > info["pdh"]) or ((info["pdh"] - price) >= 1.2 * info["atr"])
                        if pdh_room_ok:
                            open_trade(state, strat, ticker, "BUY", price, price - 1.2 * info["atr"], price + 2.4 * info["atr"], current_time)

                    elif regime == "BEARISH" and price < info["orb_low"] and price < snap["vwap"]:
                        pdl_room_ok = (price < info["pdl"]) or ((price - info["pdl"]) >= 1.2 * info["atr"])
                        if pdl_room_ok:
                            open_trade(state, strat, ticker, "SHORT", price, price + 1.2 * info["atr"], price - 2.4 * info["atr"], current_time)

                # --- STRATEGY 3: 30-Min Breakout -> Pullback -> Retest Confirmation ---
                elif strat == "S3_30M_RETEST":
                    rt = retest_tracker[ticker]
                    if (
                        regime == "BULLISH"
                        and rt["long_pulled_back"]
                        and (current_time - rt["long_broke_dt"]).total_seconds() <= 3600
                        and price > info["orb_high"]
                        and price > snap["vwap"]
                    ):
                        open_trade(state, strat, ticker, "BUY", price, price - 1.0 * info["atr"], price + 2.0 * info["atr"], current_time)

                    elif (
                        regime == "BEARISH"
                        and rt["short_pulled_back"]
                        and (current_time - rt["short_broke_dt"]).total_seconds() <= 3600
                        and price < info["orb_low"]
                        and price < snap["vwap"]
                    ):
                        open_trade(state, strat, ticker, "SHORT", price, price + 1.0 * info["atr"], price - 2.0 * info["atr"], current_time)

        summary_line = " | ".join([f"{s}: ₹{state[s]['daily_pnl']:.0f} ({state[s]['trades_taken']}/3)" for s in STRATEGIES])
        print(f"[{current_time.strftime('%H:%M:%S')}] NIFTY: {regime:7s} | {summary_line}")
        time.sleep(30)

    # 3:15 PM IST Hard End-of-Day Square Off across all strategies
    final_snaps = fetch_all_snapshots(list(setups.keys()))
    for strat in STRATEGIES:
        st = state[strat]
        for ticker, pos in list(st["positions"].items()):
            price = final_snaps[ticker]["price"] if ticker in final_snaps else pos["entry"]
            raw_pnl = (price - pos["entry"]) * pos["qty"] if pos["side"] == "BUY" else (pos["entry"] - price) * pos["qty"]
            net_pnl = raw_pnl - (pos["entry"] * pos["qty"] * COST_PCT)
            st["daily_pnl"] += net_pnl
            print(f"  [{strat} EOD EXIT] {pos['side']} {ticker} @ ₹{price:.2f} | Net P&L: ₹{net_pnl:.2f}")
            log_trade([
                now_ist().date(), strat, ticker, pos["side"], pos["entry_time"],
                round(pos["entry"], 2), round(pos["sl"], 2), round(pos["target"], 2),
                pos["qty"], now_ist().strftime("%H:%M:%S"), round(price, 2),
                "EOD", round(net_pnl, 2)
            ])

        if st["trades_taken"] == 0:
            log_trade([now_ist().date(), strat, "NONE", "-", "-", 0, 0, 0, 0, now_ist().strftime("%H:%M:%S"), 0, "NO_SETUP_TRIGGERED", 0.0])

    print("\n=== V3 PARALLEL SESSION COMPLETE ===")
    for strat in STRATEGIES:
        print(f"  {strat:18s} | Trades: {state[strat]['trades_taken']}/3 | Net Daily P&L: ₹{state[strat]['daily_pnl']:.2f}")


if __name__ == "__main__":
    run_paper_bot()
