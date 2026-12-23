import time
import csv
import os
from datetime import datetime, time as dtime
import pytz
import yfinance as yf
import pandas as pd
import numpy as np

# --- STRATEGY & RISK CONFIGURATION (₹50,000 VIRTUAL CAPITAL PER STRATEGY) ---
INDEX_TICKER = "^NSEI"  # NIFTY 50 Index used as broad market regime & chop filter
TICKERS = [
    "BAJFINANCE.NS", "BHARTIARTL.NS", "RELIANCE.NS",
    "AXISBANK.NS", "TCS.NS", "LT.NS", "ICICIBANK.NS"
]  # Replaced SBIN.NS with TCS.NS for better sector diversification
STRATEGIES = ["S3_30M_RETEST_CLEAN", "S2_30M_RELAXED"]

PAPER_CAPITAL = 50000.0       # ₹50,000 virtual capital per strategy
RISK_PER_TRADE_PCT = 0.01     # Max ₹500 risk per trade (1%)
MAX_DAILY_LOSS_PCT = 0.02     # Kill-switch at -₹1,000 daily loss per strategy (2%)
MAX_TRADES_PER_DAY = 3
INTRADAY_LEVERAGE = 4.0
COST_PCT = 0.0007             # Simulated 0.07% round-trip Indian taxes & slippage
BE_BUFFER_PCT = 0.0008        # 0.08% buffer above/below entry for breakeven trail
NIFTY_CHOP_BUFFER = 0.0015    # 0.15% (~35-40 pts) clearance outside 30m ORB
MIN_RETEST_DELAY_SEC = 120    # Require >= 2 min between initial break and pullback
SAME_DIR_SPACING_SEC = 90     # Anti-burst spacing instead of rigid 10-min lockout
LOG_FILE = "paper_trades_log.csv"
IST = pytz.timezone("Asia/Kolkata")


def now_ist():
    return datetime.now(IST)


def init_csv():
    expected_header = [
        "Date", "Strategy", "Stock", "Side", "EntryTime", "EntryPrice",
        "StopLoss", "Target", "Qty", "ExitTime", "ExitPrice", "Reason", "NetPnL"
    ]
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="") as f:
            csv.writer(f).writerow(expected_header)


def log_trade(row):
    with open(LOG_FILE, mode="a", newline="") as f:
        csv.writer(f).writerow(row)


def get_opening_ranges_and_context():
    all_symbols = [INDEX_TICKER] + TICKERS
    today = now_ist().date()

    for attempt in range(1, 5):
        print(f"[{now_ist().strftime('%H:%M:%S')}] Attempt {attempt}/4: Fetching 30-min ORB, ATR & Prior-Day Levels...")
        data = yf.download(all_symbols, period="5d", interval="15m", group_by="ticker", progress=False)
        setups = {}
        nifty_orb = None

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
                print(
                    f"  NIFTY 50       | 30m High: {nifty_orb['high']:.2f} "
                    f"(Bull > {nifty_orb['high'] * (1 + NIFTY_CHOP_BUFFER):.2f}) | "
                    f"30m Low: {nifty_orb['low']:.2f} "
                    f"(Bear < {nifty_orb['low'] * (1 - NIFTY_CHOP_BUFFER):.2f})"
                )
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
    if not nifty_orb:
        return "CHOP"
    df = yf.download(INDEX_TICKER, period="1d", interval="15m", progress=False)
    if df.empty:
        return "CHOP"
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    current_nifty = float(df["Close"].iloc[-1])

    bull_level = nifty_orb["high"] * (1 + NIFTY_CHOP_BUFFER)
    bear_level = nifty_orb["low"] * (1 - NIFTY_CHOP_BUFFER)

    if current_nifty >= bull_level:
        return "BULLISH"
    elif current_nifty <= bear_level:
        return "BEARISH"
    return "CHOP"


def fetch_all_snapshots(tickers):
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


def open_trade(state, strat, ticker, side, entry, sl, target, atr, current_time):
    qty = calculate_qty(entry, sl)
    state[strat]["positions"][ticker] = {
        "side": side,
        "entry": entry,
        "sl": sl,
        "target": target,
        "atr": atr,
        "be_moved": False,
        "qty": qty,
        "entry_time": current_time.strftime("%H:%M:%S"),
        "entry_dt": current_time
    }
    state[strat]["traded"].add(ticker)
    state[strat]["trades_taken"] += 1
    state[strat]["last_entry_dt"] = current_time
    state[strat]["last_entry_side"] = side
    print(f"  [{strat}] {side} {ticker} | Qty: {qty} @ ₹{entry:.2f} | SL: ₹{sl:.2f} | Target: ₹{target:.2f}")


def run_paper_bot():
    init_csv()
    print("=== V5 PAPER BOT (TCS REPLACES SBIN | BE TRAIL +1.0R | ANTI-BURST SPACING | S2 FIXED) ===")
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

    state = {
        s: {
            "positions": {}, "traded": set(), "trades_taken": 0, "daily_pnl": 0.0,
            "last_entry_dt": None, "last_entry_side": None
        }
        for s in STRATEGIES
    }

    retest_tracker = {
        t: {
            "long_broke_dt": None, "long_pulled_back": False, "long_pullback_dt": None,
            "short_broke_dt": None, "short_pulled_back": False, "short_pullback_dt": None
        }
        for t in setups
    }

    while now_ist().time() < dtime(15, 15):
        current_time = now_ist()
        regime = get_nifty_regime(nifty_orb)
        snapshots = fetch_all_snapshots(list(setups.keys()))

        if not snapshots:
            time.sleep(30)
            continue

        # Update Retest State Machine
        for ticker, info in setups.items():
            snap = snapshots.get(ticker)
            if not snap:
                continue
            rt = retest_tracker[ticker]
            buffer = info["orb_high"] * 0.0025

            if rt["long_broke_dt"] is None and snap["price"] > info["orb_high"]:
                rt["long_broke_dt"] = current_time
            elif rt["long_broke_dt"] is not None and not rt["long_pulled_back"]:
                elapsed = (current_time - rt["long_broke_dt"]).total_seconds()
                if MIN_RETEST_DELAY_SEC <= elapsed <= 3600:
                    if info["orb_low"] < snap["price"] <= info["orb_high"] + buffer:
                        rt["long_pulled_back"] = True
                        rt["long_pullback_dt"] = current_time

            if rt["short_broke_dt"] is None and snap["price"] < info["orb_low"]:
                rt["short_broke_dt"] = current_time
            elif rt["short_broke_dt"] is not None and not rt["short_pulled_back"]:
                elapsed = (current_time - rt["short_broke_dt"]).total_seconds()
                if MIN_RETEST_DELAY_SEC <= elapsed <= 3600:
                    if info["orb_low"] - buffer <= snap["price"] < info["orb_high"]:
                        rt["short_pulled_back"] = True
                        rt["short_pullback_dt"] = current_time

        for strat in STRATEGIES:
            st = state[strat]

            # 1. Manage Open Positions (with +1.0R Breakeven Trailing Stop)
            for ticker, pos in list(st["positions"].items()):
                snap = snapshots.get(ticker)
                if not snap or (current_time - pos["entry_dt"]).total_seconds() < 45:
                    continue

                price = snap["price"]
                exit_reason = None

                if pos["side"] == "BUY":
                    if not pos["be_moved"] and price >= pos["entry"] + (1.0 * pos["atr"]):
                        pos["sl"] = pos["entry"] * (1 + BE_BUFFER_PCT)
                        pos["be_moved"] = True
                        print(f"  [{strat} BE TRAIL] {ticker} SL moved to breakeven ₹{pos['sl']:.2f}")
                    if price <= pos["sl"]:
                        exit_reason = "BE_SL" if pos["be_moved"] else "SL"
                    elif price >= pos["target"]:
                        exit_reason = "Target"
                else:
                    if not pos["be_moved"] and price <= pos["entry"] - (1.0 * pos["atr"]):
                        pos["sl"] = pos["entry"] * (1 - BE_BUFFER_PCT)
                        pos["be_moved"] = True
                        print(f"  [{strat} BE TRAIL] {ticker} SL moved to breakeven ₹{pos['sl']:.2f}")
                    if price >= pos["sl"]:
                        exit_reason = "BE_SL" if pos["be_moved"] else "SL"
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

            # 2. Check New Entries (max 1 new entry per 30s loop)
            if regime == "CHOP":
                continue
            if st["daily_pnl"] <= -(PAPER_CAPITAL * MAX_DAILY_LOSS_PCT):
                continue
            if st["trades_taken"] >= MAX_TRADES_PER_DAY or current_time.hour >= 13:
                continue

            entered_this_loop = False
            for ticker, info in setups.items():
                if entered_this_loop or st["trades_taken"] >= MAX_TRADES_PER_DAY or ticker in st["traded"]:
                    continue
                snap = snapshots.get(ticker)
                if not snap:
                    continue

                price = snap["price"]
                # Unblocked S2 volume check (0.20x opening avg instead of 0.60x)
                vol_ok = snap["volume"] > (info["orb_vol"] * 0.20)

                def spacing_ok(target_side):
                    if st["last_entry_dt"] is None or st["last_entry_side"] != target_side:
                        return True
                    if (current_time - st["last_entry_dt"]).total_seconds() >= SAME_DIR_SPACING_SEC:
                        return True
                    return False

                # --- STRATEGY: S3_30M_RETEST_CLEAN ---
                if strat == "S3_30M_RETEST_CLEAN":
                    rt = retest_tracker[ticker]
                    if (
                        regime == "BULLISH"
                        and spacing_ok("BUY")
                        and rt["long_pulled_back"]
                        and rt["long_pullback_dt"] is not None
                        and (current_time - rt["long_pullback_dt"]).total_seconds() >= 30
                        and (current_time - rt["long_broke_dt"]).total_seconds() <= 3600
                        and price > info["orb_high"]
                        and price > snap["vwap"]
                    ):
                        open_trade(state, strat, ticker, "BUY", price, price - 1.0 * info["atr"], price + 2.0 * info["atr"], info["atr"], current_time)
                        entered_this_loop = True

                    elif (
                        regime == "BEARISH"
                        and spacing_ok("SHORT")
                        and rt["short_pulled_back"]
                        and rt["short_pullback_dt"] is not None
                        and (current_time - rt["short_pullback_dt"]).total_seconds() >= 30
                        and (current_time - rt["short_broke_dt"]).total_seconds() <= 3600
                        and price < info["orb_low"]
                        and price < snap["vwap"]
                    ):
                        open_trade(state, strat, ticker, "SHORT", price, price + 1.0 * info["atr"], price - 2.0 * info["atr"], info["atr"], current_time)
                        entered_this_loop = True

                # --- STRATEGY: S2_30M_RELAXED ---
                elif strat == "S2_30M_RELAXED":
                    coiled_ok = info["orb_width"] <= (2.0 * info["atr"])
                    gap_ok = info["gap_pct"] <= 0.02
                    if not (coiled_ok and gap_ok and vol_ok):
                        continue

                    if regime == "BULLISH" and spacing_ok("BUY") and price > info["orb_high"] and price > snap["vwap"]:
                        pdh_room_ok = (price > info["pdh"]) or ((info["pdh"] - price) >= 0.5 * info["atr"])
                        if pdh_room_ok:
                            open_trade(state, strat, ticker, "BUY", price, price - 1.2 * info["atr"], price + 2.4 * info["atr"], info["atr"], current_time)
                            entered_this_loop = True

                    elif regime == "BEARISH" and spacing_ok("SHORT") and price < info["orb_low"] and price < snap["vwap"]:
                        pdl_room_ok = (price < info["pdl"]) or ((price - info["pdl"]) >= 0.5 * info["atr"])
                        if pdl_room_ok:
                            open_trade(state, strat, ticker, "SHORT", price, price + 1.2 * info["atr"], price - 2.4 * info["atr"], info["atr"], current_time)
                            entered_this_loop = True

        summary_line = " | ".join([f"{s}: ₹{state[s]['daily_pnl']:.0f} ({state[s]['trades_taken']}/3)" for s in STRATEGIES])
        print(f"[{current_time.strftime('%H:%M:%S')}] NIFTY: {regime:7s} | {summary_line}")
        time.sleep(30)

    # 3:15 PM IST Hard End-of-Day Square Off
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

    print("\n=== V5 PARALLEL SESSION COMPLETE ===")
    for strat in STRATEGIES:
        print(f"  {strat:20s} | Trades: {state[strat]['trades_taken']}/3 | Net Daily P&L: ₹{state[strat]['daily_pnl']:.2f}")


if __name__ == "__main__":
    run_paper_bot()
