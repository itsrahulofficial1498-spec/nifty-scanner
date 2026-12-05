import json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import yfinance as yf

# Edit this list any time. Sector -> NSE symbols (no .NS needed)
SECTORS = {
    "Bank": "HDFCBANK ICICIBANK SBIN AXISBANK KOTAKBANK INDUSINDBK BANKBARODA PNB FEDERALBNK IDFCFIRSTB AUBANK CANBK",
    "Finance": "BAJFINANCE BAJAJFINSV SHRIRAMFIN CHOLAFIN MUTHOOTFIN PFC RECLTD SBILIFE HDFCLIFE ICICIGI JIOFIN",
    "IT": "TCS INFY WIPRO HCLTECH TECHM LTIM PERSISTENT COFORGE MPHASIS",
    "Auto": "MARUTI M&M BAJAJ-AUTO EICHERMOT HEROMOTOCO TVSMOTOR ASHOKLEY BOSCHLTD BHARATFORG",
    "Pharma": "SUNPHARMA DRREDDY CIPLA DIVISLAB LUPIN AUROPHARMA TORNTPHARM ZYDUSLIFE APOLLOHOSP MAXHEALTH",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA TATACONSUM DABUR GODREJCP VBL COLPAL",
    "Metal": "TATASTEEL JSWSTEEL HINDALCO VEDL JINDALSTEL SAIL NMDC HINDZINC",
    "Energy": "RELIANCE ONGC BPCL IOC GAIL COALINDIA NTPC POWERGRID TATAPOWER ADANIPOWER",
    "Infra": "LT SIEMENS ABB HAL BEL BHEL ULTRACEMCO GRASIM AMBUJACEM SHREECEM DLF LODHA POLYCAB",
    "Consumer": "BHARTIARTL INDIGO TITAN ASIANPAINT TRENT DMART ETERNAL HAVELLS PIDILITIND ADANIENT ADANIPORTS",
}
SYM = {s: sec for sec, names in SECTORS.items() for s in names.split()}
tickers = [s + ".NS" for s in SYM]

raw = yf.download(tickers, period="5d", interval="5m", group_by="ticker",
                  progress=False, threads=True, auto_adjust=False)

stocks = []
for s, sec in SYM.items():
    try:
        df = raw[s + ".NS"].dropna(subset=["Close"])
        df = df.assign(day=df.index.date)
        days = sorted(df.day.unique())
        if len(days) < 2:
            continue
        t, prev = df[df.day == days[-1]], df[df.day < days[-1]]
        price = float(t.Close.iloc[-1])
        pc = float(prev.Close.iloc[-1])
        chg = (price / pc - 1) * 100
        n = len(t)
        # relative volume: today's volume so far vs same candles on earlier days
        past = [float(g.Volume.iloc[:n].sum()) for _, g in prev.groupby("day")]
        relvol = float(t.Volume.sum()) / max(np.mean(past), 1)
        tp = (t.High + t.Low + t.Close) / 3
        vwap = float((tp * t.Volume).sum() / max(t.Volume.sum(), 1))
        hi, lo = float(t.High.max()), float(t.Low.min())
        pos = (price - lo) / (hi - lo) if hi > lo else 0.5  # 0 = day low, 1 = day high
        # volume profile over 5 days
        edges = np.linspace(df.Low.min(), df.High.max(), 21)
        mid = (df.High + df.Low) / 2
        vol, _ = np.histogram(mid, bins=edges, weights=df.Volume)
        centers = (edges[:-1] + edges[1:]) / 2
        poc = int(vol.argmax())
        below = np.where(centers < price)[0]
        above = np.where(centers > price)[0]
        sup = float(centers[below[vol[below].argmax()]]) if len(below) else lo
        res = float(centers[above[vol[above].argmax()]]) if len(above) else hi
        up = chg >= 0
        score = (40 * min(abs(chg) / 3, 1) + 30 * min(relvol / 2, 1)
                 + 15 * ((price > vwap) == up) + 15 * ((pos > 0.5) == up))
        stocks.append(dict(sym=s, sector=sec, price=round(price, 2), chg=round(chg, 2),
                           score=int(round(score)), bias="Bullish" if up else "Bearish",
                           relvol=round(relvol, 2), vwap=round(vwap, 2),
                           support=round(sup, 2), resistance=round(res, 2),
                           zlo=round(float(edges[poc]), 2), zhi=round(float(edges[poc + 1]), 2)))
    except Exception as e:
        print("skip", s, e)

sectors = {}
for x in stocks:
    sectors.setdefault(x["sector"], []).append(x["chg"])
out = dict(
    updated=datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %H:%M IST"),
    bull=sum(x["bias"] == "Bullish" for x in stocks),
    bear=sum(x["bias"] == "Bearish" for x in stocks),
    sectors=sorted([{"name": k, "chg": round(float(np.mean(v)), 2)} for k, v in sectors.items()],
                   key=lambda d: -d["chg"]),
    stocks=sorted(stocks, key=lambda d: -d["score"]),
)
json.dump(out, open("data.json", "w"))
print("saved", len(stocks), "stocks")
