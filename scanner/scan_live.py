#!/usr/bin/env python3
"""Intraday pulse (every ~30 min while NSE is open): live prices for every stock the app recommends,
plus today's breakout movers. Writes data/live.json. Light and fast: no fundamentals, no model training."""
import json, os, sys, time, datetime as dt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NOW = dt.datetime.now(IST)


def load(n, d):
    try:
        return json.load(open(os.path.join(DATA, n)))
    except Exception:
        return d


def main():
    import yfinance as yf
    t0 = time.time()
    mins = NOW.hour * 60 + NOW.minute
    if NOW.weekday() >= 5 or not (9 * 60 + 10 <= mins <= 15 * 60 + 45):
        print('market closed — skip'); open(os.path.join(ROOT, '.skip'), 'w').write('1'); return
    sc, tr, lg = load('scan.json', {}), load('trader.json', {}), load('log.json', {})
    liquid = [x['s'] for x in sc.get('stocks', []) if (x.get('tv') or 0) >= 3 and (x.get('px') or 0) >= 10]
    want = set(liquid)
    for rows in (tr.get('model') or {}).values():
        want |= {r['s'] for r in rows}
    for v in (tr.get('event_stocks') or {}).values():
        want |= {r['s'] for r in v.get('up', [])}
    want |= {r['s'] for r in lg.get('records', []) if r.get('st') in ('pending', 'open')}
    for h in ('1W', '1M', '3M', '6M', '1Y', '>1Y'):
        want |= set((sc.get('picks') or {}).get(h, [])[:20])
    syms = sorted(want)
    quotes, movers = {}, []
    for i in range(0, len(syms), 200):
        chunk = [s + '.NS' for s in syms[i:i + 200]]
        try:
            df = yf.download(chunk, period='1mo', interval='1d', group_by='ticker', auto_adjust=False, threads=True, progress=False)
        except Exception as e:
            print('WARN', e); continue
        for t in chunk:
            try:
                d = df[t].dropna(subset=['Close'])
                if len(d) < 3:
                    continue
                last, prev = d.iloc[-1], d.iloc[-2]
                if pd.Timestamp(d.index[-1]).date() != NOW.date():
                    continue  # no bar for today yet
                s = t[:-3]
                chg = (last['Close'] / prev['Close'] - 1) * 100
                quotes[s] = [round(float(last['Close']), 2), round(float(chg), 2), round(float(last['High']), 2), round(float(last['Low']), 2), round(float(last['Open']), 2)]
                hi20 = float(d['High'].iloc[-21:-1].max())
                frac = max(0.15, min(1.0, (mins - 555) / 375))  # share of the session elapsed
                vr = float(last['Volume']) / max(1.0, float(d['Volume'].iloc[-21:-1].mean())) / frac
                if s in liquid and chg >= 2.5 and last['Close'] >= hi20 and vr >= 1.5:
                    movers.append({'s': s, 'px': quotes[s][0], 'chg': quotes[s][1], 'vr': round(vr, 1), 'hi20': round(hi20, 2), 'clv': round(float((last['Close'] - last['Low']) / max(1e-9, last['High'] - last['Low'])), 2)})
            except Exception:
                pass
        time.sleep(1)
    movers.sort(key=lambda m: -(m['chg'] * min(m['vr'], 5) * (0.5 + m['clv'])))
    names = {x['s']: x['n'] for x in sc.get('stocks', [])}
    for m in movers:
        m['n'] = names.get(m['s'], m['s'])
    json.dump({'generated': NOW.isoformat(timespec='minutes'), 'quotes': quotes, 'movers': movers[:25], 'secs': round(time.time() - t0)},
              open(os.path.join(DATA, 'live.json'), 'w'), separators=(',', ':'))
    print(f'live: {len(quotes)} quotes, {len(movers)} movers in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
