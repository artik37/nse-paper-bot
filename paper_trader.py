import time
import csv
import os
from datetime import datetime, time as dtime
import pytz
import yfinance as yf
import pandas as pd
import numpy as np

# --- STRATEGY & RISK CONFIGURATION (₹50,000 VIRTUAL CAPITAL) ---
INDEX_TICKER = "^NSEI"  # NIFTY 50 Index used as broad market trend filter
TICKERS = [
    "BAJFINANCE.NS", "BHARTIARTL.NS", "RELIANCE.NS",
    "AXISBANK.NS", "SBIN.NS", "LT.NS"
]
PAPER_CAPITAL = 50000.0       # ₹50,000 virtual simulation capital
RISK_PER_TRADE_PCT = 0.01     # Max ₹500 risk per trade (1%)
MAX_DAILY_LOSS_PCT = 0.02     # Kill-switch at -₹1,000 daily loss (2%)
MAX_TRADES_PER_DAY = 3
INTRADAY_LEVERAGE = 4.0
COST_PCT = 0.0007             # Simulated 0.07% round-trip Indian taxes & slippage
LOG_FILE = "paper_trades_log.csv"
IST = pytz.timezone("Asia/Kolkata")

def now_ist():
    return datetime.now(IST)

def init_csv():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Date", "Stock", "EntryTime", "EntryPrice",
                "StopLoss", "Target", "Qty", "ExitTime",
                "ExitPrice", "Reason", "NetPnL"
            ])

def log_trade(row):
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)

def get_opening_ranges_and_atr():
    """Fetches recent 15m data with retries in case Yahoo Finance delays the 9:15 AM candle."""
    all_symbols = [INDEX_TICKER] + TICKERS
    today = now_ist().date()

    for attempt in range(1, 5):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Attempt {attempt}/4: Fetching 9:15-9:30 AM Opening Ranges...")
        data = yf.download(all_symbols, period="5d", interval="15m", group_by="ticker", progress=False)
        setups = {}
        nifty_orb = None

        # 1. Extract NIFTY 50 Opening Range
        if INDEX_TICKER in data:
            nifty_df = data[INDEX_TICKER].dropna().copy()
            if not nifty_df.empty:
                nifty_df.index = nifty_df.index.tz_convert("Asia/Kolkata")
                nifty_today = nifty_df[nifty_df.index.date == today].between_time("09:15", "09:15")
                if not nifty_today.empty:
                    nifty_orb = {
                        "open": float(nifty_today["Open"].iloc[0]),
                        "high": float(nifty_today["High"].iloc[0]),
                        "low": float(nifty_today["Low"].iloc[0])
                    }

        # 2. Extract Stock Opening Ranges & 14-Period ATR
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
            first_candle = today_df.between_time("09:15", "09:15")
            if first_candle.empty or pd.isna(first_candle["ATR"].iloc[0]):
                continue

            setups[ticker] = {
                "orb_high": float(first_candle["High"].iloc[0]),
                "orb_vol": float(first_candle["Volume"].iloc[0]),
                "atr": float(first_candle["ATR"].iloc[0]),
                "traded_today": False
            }

        if setups:
            if nifty_orb:
                print(f"  NIFTY 50       | 9:15 Open: {nifty_orb['open']:.2f} | ORB Low: {nifty_orb['low']:.2f}")
            for t, s in setups.items():
                print(f"  {t:14s} | ORB High: ₹{s['orb_high']:.2f} | ATR: ₹{s['atr']:.2f}")
            return nifty_orb, setups

        print("9:15 AM candle not ready yet. Waiting 60 seconds before retry...")
        time.sleep(60)

    return None, {}

def is_nifty_bullish(nifty_orb):
    """Returns True only if NIFTY 50 is trading above its 9:15 AM open and above its 9:30 ORB low."""
    if not nifty_orb:
        return True
    df = yf.download(INDEX_TICKER, period="1d", interval="15m", progress=False)
    if df.empty:
        return True
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    current_nifty = float(df["Close"].iloc[-1])
    return current_nifty >= nifty_orb["open"] and current_nifty > nifty_orb["low"]

def get_live_snapshot(ticker):
    """Fetches latest intraday 15m candles to check live price, VWAP, and volume."""
    df = yf.download(ticker, period="1d", interval="15m", progress=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert("Asia/Kolkata")

    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    vwap = (typical * df["Volume"]).cumsum() / df["Volume"].cumsum()

    latest = df.iloc[-1]
    return {
        "price": float(latest["Close"]),
        "high": float(latest["High"]),
        "low": float(latest["Low"]),
        "volume": float(latest["Volume"]),
        "vwap": float(vwap.iloc[-1])
    }

def run_paper_bot():
    init_csv()
    print("=== SAFE PAPER-TRADING BOT STARTED (ZERO REAL ORDERS) ===")
    print(f"Virtual Capital: ₹{PAPER_CAPITAL:.2f} | Logging to: {LOG_FILE}\n")

    # Safety guard: exit immediately if triggered way before market open (prevents hitting GitHub's 6h limit)
    if now_ist().time() < dtime(9, 10):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Too early (before 9:10 AM IST). Exiting so we don't hit the 6-hour limit.")
        return

    while now_ist().time() < dtime(9, 30):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Waiting for 9:30 AM Opening Range to complete...")
        time.sleep(15)

    if now_ist().time() >= dtime(15, 15):
        print("Market is closed for today (past 3:15 PM IST). Will run automatically on the next trading morning.")
        return

    nifty_orb, setups = get_opening_ranges_and_atr()
    if not setups:
        print("Could not fetch today's 9:15 AM candles (market holiday or data delay).")
        log_trade([now_ist().date(), "SYSTEM", "-", 0, 0, 0, 0, now_ist().strftime("%H:%M:%S"), 0, "NO_DATA_OR_HOLIDAY", 0.0])
        return

    open_positions = {}
    trades_taken = 0
    daily_pnl = 0.0

    while now_ist().time() < dtime(15, 15):
        current_time = now_ist()

        if daily_pnl <= -(PAPER_CAPITAL * MAX_DAILY_LOSS_PCT):
            print(f"\n[KILL-SWITCH TRIGGERED] Daily loss limit reached (₹{daily_pnl:.2f}). Stopping new entries.")
            break

        market_healthy = is_nifty_bullish(nifty_orb)

        for ticker, info in setups.items():
            snap = get_live_snapshot(ticker)
            if not snap:
                continue

            # 1. Manage Open Paper Position using live price (avoids false exits from pre-entry candle wicks)
            if ticker in open_positions:
                pos = open_positions[ticker]

                # Require at least 45 seconds after entry before checking exits
                if (current_time - pos["entry_dt"]).total_seconds() < 45:
                    continue

                exit_reason = None
                exit_price = snap["price"]

                if snap["price"] <= pos["sl"]:
                    exit_reason, exit_price = "SL", snap["price"]
                elif snap["price"] >= pos["target"]:
                    exit_reason, exit_price = "Target", snap["price"]

                if exit_reason:
                    pnl = (exit_price - pos["entry"]) * pos["qty"] - (pos["entry"] * pos["qty"] * COST_PCT)
                    daily_pnl += pnl
                    print(f"\n[PAPER EXIT - {exit_reason}] {ticker} @ ₹{exit_price:.2f} | Net P&L: ₹{pnl:.2f}")
                    log_trade([
                        current_time.date(), ticker, pos["entry_time"], round(pos["entry"], 2),
                        round(pos["sl"], 2), round(pos["target"], 2), pos["qty"],
                        current_time.strftime("%H:%M:%S"), round(exit_price, 2), exit_reason, round(pnl, 2)
                    ])
                    del open_positions[ticker]

            # 2. Check New Paper Entry (Only if NIFTY 50 filter is bullish & before 1:00 PM)
            elif (
                market_healthy
                and not info["traded_today"]
                and trades_taken < MAX_TRADES_PER_DAY
                and current_time.hour < 13
            ):
                if (
                    snap["price"] > info["orb_high"]
                    and snap["price"] > snap["vwap"]
                    and snap["volume"] > (info["orb_vol"] * 0.6)
                ):
                    entry = snap["price"]
                    sl = entry - (1.2 * info["atr"])
                    target = entry + (2.4 * info["atr"])
                    risk_per_share = entry - sl

                    risk_qty = int((PAPER_CAPITAL * RISK_PER_TRADE_PCT) / risk_per_share)
                    max_qty = int(((PAPER_CAPITAL * INTRADAY_LEVERAGE) / 3) / entry)
                    qty = max(1, min(risk_qty, max_qty))

                    open_positions[ticker] = {
                        "entry": entry,
                        "sl": sl,
                        "target": target,
                        "qty": qty,
                        "entry_time": current_time.strftime("%H:%M:%S"),
                        "entry_dt": current_time
                    }
                    info["traded_today"] = True
                    trades_taken += 1
                    print(f"\n[PAPER BUY] {ticker} | Qty: {qty} @ ₹{entry:.2f} | SL: ₹{sl:.2f} | Target: ₹{target:.2f}")

        status = "BULLISH" if market_healthy else "BEARISH (Entries Paused)"
        print(f"[{current_time.strftime('%H:%M:%S')}] NIFTY: {status} | Open: {len(open_positions)} | Trades: {trades_taken}/{MAX_TRADES_PER_DAY} | Daily P&L: ₹{daily_pnl:.2f}")
        time.sleep(30)

    # 3:15 PM End-of-Day Square Off
    for ticker, pos in list(open_positions.items()):
        snap = get_live_snapshot(ticker)
        exit_price = snap["price"] if snap else pos["entry"]
        pnl = (exit_price - pos["entry"]) * pos["qty"] - (pos["entry"] * pos["qty"] * COST_PCT)
        daily_pnl += pnl
        print(f"\n[PAPER EOD EXIT] {ticker} @ ₹{exit_price:.2f} | Net P&L: ₹{pnl:.2f}")
        log_trade([
            now_ist().date(), ticker, pos["entry_time"], round(pos["entry"], 2),
            round(pos["sl"], 2), round(pos["target"], 2), pos["qty"],
            now_ist().strftime("%H:%M:%S"), round(exit_price, 2), "EOD", round(pnl, 2)
        ])

    # Log a heartbeat row if 0 trades triggered all day so CSV always confirms the bot ran
    if trades_taken == 0:
        log_trade([now_ist().date(), "NONE", "-", 0, 0, 0, 0, now_ist().strftime("%H:%M:%S"), 0, "NO_SETUP_TRIGGERED", 0.0])

    print(f"\n=== SESSION COMPLETE | Final Daily Paper P&L: ₹{daily_pnl:.2f} ===")

if __name__ == "__main__":
    run_paper_bot()
