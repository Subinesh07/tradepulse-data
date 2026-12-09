"""Prediction log: every pick the app shows is recorded on the day it is made, then scored against real prices.
Rule: buy at the next session's open (skipped if it opens too far above the signal close, when the pick has that rule);
exit at target, stop or trailing stop (a gap through a level exits at the open), or at the close of the last holding session.
Uses the exact same exit simulator as the model's training, so live and tested results are comparable."""
import json, os, math
import numpy as np
import pandas as pd

KEEP_DAYS = 220
HOLD = {'day': 1, 'week': 5, 'month': 21, '1W': 5, '1M': 21, '3M': 63, 'event1': 1, 'event3': 3}


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {'records': []}


def add(L, date, items):
    """items: list of dicts with src, hz, s, n, p (prob %), T, S (target/stop %), ref (close on signal day), note."""
    keys = {(r['d'], r['src'], r['hz'], r['s']) for r in L['records']}
    # re-running on the same day replaces that day's picks of the same source/horizon
    srcs = {(i['src'], i['hz']) for i in items}
    L['records'] = [r for r in L['records'] if not (r['d'] == date and (r['src'], r['hz']) in srcs and r.get('st') == 'pending')]
    keys = {(r['d'], r['src'], r['hz'], r['s']) for r in L['records']}
    for i in items:
        k = (date, i['src'], i['hz'], i['s'])
        if k in keys:
            continue
        L['records'].append({'id': f'{date}|{i["src"]}|{i["hz"]}|{i["s"]}', 'd': date, 'src': i['src'], 'hz': i['hz'], 's': i['s'], 'n': i.get('n', i['s']),
                             'p': i.get('p'), 'T': round(float(i['T']), 2), 'S': round(float(i['S']), 2), 'ref': i.get('ref'), 'note': i.get('note', ''), 'st': 'pending',
                             **({'TR': round(float(i['TR']), 2)} if i.get('TR') else {}), **({'gap': i['gap']} if i.get('gap') is not None else {}),
                             **({'H': int(i['H'])} if i.get('H') else {}), **({'act': bool(i['act'])} if 'act' in i else {}), **({'ix': i['ix']} if i.get('ix') else {})})


def _bars_after(df, date):
    ix = pd.DatetimeIndex(df.index)
    ix = ix.tz_localize(None) if ix.tz is not None else ix
    k = int(ix.searchsorted(pd.Timestamp(date), side='right'))
    return df.iloc[k:], ix[k:]


def evaluate(L, prices, nifty):
    from model import simulate
    for r in L['records']:
        if r['st'] in ('win', 'loss', 'exit', 'skip'):
            continue
        df = prices.get(r['s'])
        if df is None or not len(df):
            continue
        b, ix = _bars_after(df, r['d'])
        if not len(b):
            continue
        H = r.get('H') or HOLD.get(r['hz'], 5)
        o, h, l, c = (b[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
        e = o[0]
        if not e or math.isnan(e):
            continue
        r['entry'], r['ed'] = round(float(e), 2), str(ix[0].date())
        if r.get('gap') is not None and r.get('ref') and (e / r['ref'] - 1) * 100 > r['gap']:
            r['st'], r['ret'], r['xd'] = 'skip', 0.0, str(ix[0].date())  # opened too high: the rule says don't buy
            continue
        n = min(H, len(b))
        T = np.array([r['T'] if r['T'] < 900 else np.nan]); S = np.array([r['S'] if r['S'] < 900 else np.nan])
        TR = np.array([r['TR']]) if r.get('TR') else None
        ret, kind = simulate(o[None, :n], h[None, :n], l[None, :n], c[None, :n], T, S, TR)
        ret, kind = float(ret[0]), int(kind[0])
        if kind == 3 and len(b) < H:
            r['st'], r['ret'], r['last'] = 'open', round(float((c[-1] / e - 1) * 100), 2), round(float(c[-1]), 2)
            continue
        # exit session index
        st = {1: 'win', 2: 'loss', 3: 'exit'}[kind]
        if kind == 2 and ret > 0:
            st = 'win'  # trailing stop locked in a profit
        j = n - 1
        if kind != 3:
            for jj in range(n):
                rr, kk = simulate(o[None, :jj + 1], h[None, :jj + 1], l[None, :jj + 1], c[None, :jj + 1], T, S, TR)
                if int(kk[0]) != 3:
                    j = jj
                    break
        r['st'], r['ret'], r['xd'] = st, round(ret, 2), str(ix[j].date())
        try:  # Nifty over the same window, for comparison
            nb, nix = _bars_after(nifty, r['d'])
            if len(nb) > j:
                r['nifty'] = round(float((nb['Close'].values[j] / nb['Open'].values[0] - 1) * 100), 2)
        except Exception:
            pass


def guard(L, hz, cost, need=15, last=20):
    """Live check on the app's own buy signals for a horizon. Paused ('cool') when the latest real buy signals lose money on average."""
    rs = sorted([r for r in L['records'] if r['src'] == 'trader' and r['hz'] == hz and r['st'] in ('win', 'loss', 'exit')], key=lambda r: r['d'])
    buys = [r['ret'] - cost for r in rs if r.get('act') or r.get('note') == 'buy'][-last:]
    shadow = [r['ret'] - cost for r in rs][-40:]
    g = {'buys': len(buys), 'buy_avg': round(float(np.mean(buys)), 2) if buys else None, 'shadow': len(shadow), 'shadow_avg': round(float(np.mean(shadow)), 2) if shadow else None}
    g['cool'] = bool(len(buys) >= need and g['buy_avg'] < 0)
    return g


def summary(L):
    out = {}
    for r in L['records']:
        k = f'{r["src"]}|{r["hz"]}'
        g = out.setdefault(k, {'src': r['src'], 'hz': r['hz'], 'closed': 0, 'wins': 0, 'targets': 0, 'stops': 0, 'sum': 0.0, 'nifty': 0.0, 'open': 0, 'pending': 0})
        if r['st'] == 'skip':
            g['skipped'] = g.get('skipped', 0) + 1
        elif r['st'] in ('win', 'loss', 'exit'):
            g['closed'] += 1
            g['wins'] += r['ret'] > 0
            g['targets'] += r['st'] == 'win'
            g['stops'] += r['st'] == 'loss'
            g['sum'] += r['ret']
            g['nifty'] += r.get('nifty') or 0
            if r.get('act') or r.get('note') == 'buy':
                g['b_n'] = g.get('b_n', 0) + 1; g['b_w'] = g.get('b_w', 0) + (r['ret'] > 0); g['b_s'] = g.get('b_s', 0.0) + r['ret']
        elif r['st'] == 'open':
            g['open'] += 1
        else:
            g['pending'] += 1
    for g in out.values():
        n = g['closed']
        g['win'] = round(g['wins'] / n * 100, 1) if n else None
        g['avg'] = round(g['sum'] / n, 2) if n else None
        g['nifty_avg'] = round(g['nifty'] / n, 2) if n else None
        g['sum'] = round(g['sum'], 1)
        if g.get('b_n'):
            g['buy'] = {'n': g['b_n'], 'win': round(g['b_w'] / g['b_n'] * 100, 1), 'avg': round(g['b_s'] / g['b_n'], 2)}
        for x in ('b_n', 'b_w', 'b_s'):
            g.pop(x, None)
    return list(out.values())


def prune(L, today):
    cut = (pd.Timestamp(today) - pd.Timedelta(days=KEEP_DAYS)).date().isoformat()
    L['records'] = [r for r in L['records'] if r['d'] >= cut]
