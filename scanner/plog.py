"""Prediction log: every pick the app shows is recorded on the day it is made, then scored against real prices.
Rule: buy at the next session's open; exit at target, at stop, or at the close of the last holding session.
Same-day target+stop counts as a stop (conservative)."""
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
                             'p': i.get('p'), 'T': round(float(i['T']), 2), 'S': round(float(i['S']), 2), 'ref': i.get('ref'), 'note': i.get('note', ''), 'st': 'pending'})


def _bars_after(df, date):
    ix = pd.DatetimeIndex(df.index)
    ix = ix.tz_localize(None) if ix.tz is not None else ix
    k = int(ix.searchsorted(pd.Timestamp(date), side='right'))
    return df.iloc[k:], ix[k:]


def evaluate(L, prices, nifty):
    for r in L['records']:
        if r['st'] in ('win', 'loss', 'exit'):
            continue
        df = prices.get(r['s'])
        if df is None or not len(df):
            continue
        b, ix = _bars_after(df, r['d'])
        if not len(b):
            continue
        H = HOLD.get(r['hz'], 5)
        o, h, l, c = (b[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
        e = o[0]
        if not e or math.isnan(e):
            continue
        tp, sp = e * (1 + r['T'] / 100), e * (1 - r['S'] / 100)
        r['entry'], r['ed'] = round(float(e), 2), str(ix[0].date())
        res, jx = None, None
        for j in range(min(H, len(b))):
            if l[j] <= sp:
                res, st, jx = -r['S'], 'loss', j
                break
            if h[j] >= tp:
                res, st, jx = r['T'], 'win', j
                break
        if res is None:
            if len(b) >= H:
                res, st, jx = (c[H - 1] / e - 1) * 100, 'exit', H - 1
            else:
                r['st'], r['ret'], r['last'] = 'open', round(float((c[-1] / e - 1) * 100), 2), round(float(c[-1]), 2)
                continue
        j = jx
        r['st'], r['ret'], r['xd'] = st, round(float(res), 2), str(ix[j].date())
        try:  # Nifty over the same window, for comparison
            nb, nix = _bars_after(nifty, r['d'])
            if len(nb) > j:
                r['nifty'] = round(float((nb['Close'].values[j] / nb['Open'].values[0] - 1) * 100), 2)
        except Exception:
            pass


def summary(L):
    out = {}
    for r in L['records']:
        k = f'{r["src"]}|{r["hz"]}'
        g = out.setdefault(k, {'src': r['src'], 'hz': r['hz'], 'closed': 0, 'wins': 0, 'targets': 0, 'stops': 0, 'sum': 0.0, 'nifty': 0.0, 'open': 0, 'pending': 0})
        if r['st'] in ('win', 'loss', 'exit'):
            g['closed'] += 1
            g['wins'] += r['ret'] > 0
            g['targets'] += r['st'] == 'win'
            g['stops'] += r['st'] == 'loss'
            g['sum'] += r['ret']
            g['nifty'] += r.get('nifty') or 0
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
    return list(out.values())


def prune(L, today):
    cut = (pd.Timestamp(today) - pd.Timedelta(days=KEEP_DAYS)).date().isoformat()
    L['records'] = [r for r in L['records'] if r['d'] >= cut]
