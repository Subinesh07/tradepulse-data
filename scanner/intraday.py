#!/usr/bin/env python3
"""Intraday engine: stores 15-minute bars every trading day (history grows, so the model improves) and
weekly re-tests opening-range-breakout (ORB) setups on that history. Writes data/intraday.json, which the
phone app uses live between 9:30 and 11:15 to flag entries with stop, target and a 15:15 exit.

Usage:  intraday.py store    (after the close: save today's bars; first run backfills the last ~60 days)
        intraday.py learn    (weekly: re-test setups, choose on older days, confirm on the newest third)
"""
import glob, itertools, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan

STORE = os.path.join(scan.HERE, '..', 'store', 'intraday')
OUT = os.path.join(scan.DATA, 'intraday.json')
COST = 0.10  # % round trip, intraday (MIS)
BAR = '15m'
UNIVERSE = ('nifty50', 'next50', 'midcap150')


def universe():
    import indices as IX
    d = IX.load(scan.DATA, scan.http, scan.log)
    syms = sorted(set(sum([d['members'].get(k, []) for k in UNIVERSE], [])))
    return syms, d


def fetch(syms, period):
    import yfinance as yf
    out = []
    for i in range(0, len(syms), 50):
        part = syms[i:i + 50]
        try:
            d = yf.download([s + '.NS' for s in part], period=period, interval=BAR, group_by='ticker', auto_adjust=False, progress=False, threads=True)
        except Exception as e:
            scan.log('WARN intraday fetch', e)
            continue
        for s in part:
            try:
                x = d[s + '.NS'].dropna(subset=['Close'])
            except Exception:
                continue
            if not len(x):
                continue
            idx = x.index.tz_convert('Asia/Kolkata') if x.index.tz is not None else x.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
            out.append(pd.DataFrame({'s': s, 'd': idx.strftime('%Y-%m-%d'), 't': idx.strftime('%H:%M'), 'o': x['Open'].values, 'h': x['High'].values,
                                     'l': x['Low'].values, 'c': x['Close'].values, 'v': x['Volume'].values}))
    return pd.concat(out) if out else pd.DataFrame()


def store():
    os.makedirs(STORE, exist_ok=True)
    syms, _ = universe()
    have = {os.path.basename(p)[:10] for p in glob.glob(os.path.join(STORE, '*.parquet'))}
    period = '5d' if len(have) >= 20 else '60d'
    df = fetch(syms, period)
    if not len(df):
        scan.log('intraday store: no data')
        return
    today = scan.NOW.date().isoformat()
    n = 0
    for d, g in df.groupby('d'):
        if d in have and d != today:
            continue
        if g['t'].max() < '15:15' and d == today:
            continue  # incomplete session
        if g['s'].nunique() < 0.6 * len(syms):
            continue
        g = g[(g['t'] >= '09:15') & (g['t'] <= '15:15')].drop(columns='d')
        for c in ('o', 'h', 'l', 'c'):
            g[c] = g[c].astype(np.float32)
        g['v'] = g['v'].astype(np.int64)
        g.to_parquet(os.path.join(STORE, f'{d}.parquet'), index=False)
        n += 1
    scan.log(f'intraday store: wrote {n} day(s); total {len(have) + n}')
    update_cand()


def candidates(B, members=None):
    """Context the phone needs before the open: last close, 10-day average opening-range volume, trend."""
    days = sorted(B['d'].unique())[-25:]
    X = B[B['d'].isin(days)]
    cl = X.sort_values('t').groupby(['s', 'd'])['c'].last().unstack()
    orv = {n: X[X['t'] <= t].groupby(['s', 'd'])['v'].sum().unstack() for n, t in ((1, '09:15'), (2, '09:30'))}
    cand = {}
    for s in cl.index:
        c = cl.loc[s].dropna()
        if len(c) < 5:
            continue
        ov = {n: (orv[n].loc[s].dropna().tail(10) if s in orv[n].index else pd.Series(dtype=float)) for n in (1, 2)}
        cand[s] = {'ix': [k for k, m in (members or {}).items() if s in m], 'pc': round(float(c.iloc[-1]), 2), 'up': int(c.iloc[-1] > c.tail(20).mean()), **{f'orv{n}': (int(ov[n].mean()) if len(ov[n]) else None) for n in (1, 2)}}
    return cand


def update_cand():
    B = load_days(last=25)
    if not len(B):
        return
    try:
        out = json.load(open(OUT))
    except Exception:
        out = {}
    _, d = universe()
    out['cand'], out['cand_day'] = candidates(B, {k: set(v) for k, v in d.get('members', {}).items()}), sorted(B['d'].unique())[-1]
    json.dump(out, open(OUT, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def load_days(last=None):
    files = sorted(glob.glob(os.path.join(STORE, '*.parquet')))
    if last:
        files = files[-last:]
    parts = []
    for p in files:
        g = pd.read_parquet(p)
        g['d'] = os.path.basename(p)[:10]
        parts.append(g)
    return pd.concat(parts) if parts else pd.DataFrame()


def day_matrix(B):
    """-> dict per (s, d): arrays of 25 bars (09:15..15:15)."""
    times = [f'{h:02d}:{m:02d}' for h in range(9, 16) for m in (0, 15, 30, 45) if '09:15' <= f'{h:02d}:{m:02d}' <= '15:15']
    B = B[B['t'].isin(times)]
    piv = {}
    for k in ('o', 'h', 'l', 'c', 'v'):
        piv[k] = B.pivot_table(index=['s', 'd'], columns='t', values=k, aggfunc='first').reindex(columns=times)
    return piv, times


def setups_eval(piv, daily, params):
    """Simulate one ORB rule on every stock-day. Returns DataFrame(d, s, ret, rank_key) for triggered trades."""
    o, h, l, c, v = (piv[k].values.astype(float) for k in ('o', 'h', 'l', 'c', 'v'))
    idx = piv['o'].index
    n, T = o.shape
    orb = params['orb']
    orh, orl = np.nanmax(h[:, :orb], 1), np.nanmin(l[:, :orb], 1)
    orv = np.nansum(v[:, :orb], 1)
    cumv = np.nancumsum(v, 1)
    vwap = np.nancumsum(v * (h + l + c) / 3, 1) / np.where(cumv > 0, cumv, np.nan)
    info = daily.reindex(idx)
    rvol = orv / info[f'orv10_{orb}'].values
    gap = (o[:, 0] / info['pc'].values - 1) * 100
    ok = np.isfinite(orh) & np.isfinite(rvol)
    if params['rvol']:
        ok &= rvol >= params['rvol']
    if params['gap'] == 'mid':
        ok &= (gap > -1) & (gap < 2)
    if params['trend']:
        ok &= info['up'].values > 0
    cutoff = params['cutoff']  # last bar index allowed for the trigger close
    trig = np.full(n, -1)
    for j in range(orb, cutoff + 1):
        cond = ok & (trig < 0) & (c[:, j] > orh)
        if params['vwap']:
            cond &= c[:, j] > vwap[:, j]
        trig[cond] = j
    rows = np.where((trig >= 0) & (trig + 1 < T))[0]
    rec = []
    for i in rows:
        j = trig[i] + 1
        e = o[i, j]
        if not np.isfinite(e) or e <= 0:
            continue
        stop = orl[i] if params['stop'] == 'orl' else e - params['stop'] * (orh[i] - orl[i])
        risk = e - stop
        if risk <= 0 or risk / e > 0.04:
            continue  # stop too far for an intraday trade
        tgt = e + params['tgt'] * risk if params['tgt'] else np.inf
        px = None
        for jj in range(j, T):
            if jj > j and o[i, jj] <= stop:
                px = o[i, jj]; break  # gapped through the stop between bars
            if l[i, jj] <= stop:
                px = stop; break  # stop checked before target (conservative)
            if h[i, jj] >= tgt:
                px = max(tgt, o[i, jj]) if jj > j else tgt; break
        if px is None:
            px = c[i, T - 1]  # exit at 15:15
        rec.append((idx[i][0], idx[i][1], int(trig[i]), (px / e - 1) * 100 - COST, rvol[i]))
    return pd.DataFrame(rec, columns=['s', 'd', 'trig', 'ret', 'rv'])


def daily_info(B):
    """Per stock-day context known before the open: previous close, 10-day average opening-range volume, trend (above 20-day avg)."""
    last = B.sort_values('t').groupby(['s', 'd']).agg(c=('c', 'last'), v1=('v', 'first')).reset_index().sort_values(['s', 'd'])
    x = last
    for n, t in ((1, '09:15'), (2, '09:30')):
        x = x.merge(B[B['t'] <= t].groupby(['s', 'd'])['v'].sum().rename(f'orv{n}').reset_index(), on=['s', 'd'], how='left')
    g = x.groupby('s')
    x['pc'] = g['c'].shift(1)
    for n in (1, 2):
        x[f'orv10_{n}'] = g[f'orv{n}'].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    x['up'] = (x['pc'] > g['c'].transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())).astype(float)
    return x.set_index(['s', 'd'])


GRID = {'orb': [1, 2], 'vwap': [0, 1], 'rvol': [0, 1.5, 2.5], 'gap': ['any', 'mid'], 'trend': [0, 1], 'stop': ['orl', 0.5], 'tgt': [1.5, 2.0, None], 'cutoff': [7]}
TOPN = [3, 5]


def learn():
    B = load_days()
    if not len(B):
        scan.log('intraday learn: no data')
        return
    days = sorted(B['d'].unique())
    scan.log(f'intraday learn: {len(days)} days, {B["s"].nunique()} stocks')
    info = daily_info(B)
    piv, times = day_matrix(B)
    usable = [d for d in days if d >= days[min(len(days) - 1, 10)]]  # need 10 days of history for relative volume
    cut = usable[int(len(usable) * 2 / 3)] if len(usable) >= 15 else None
    keys = list(GRID)
    rows = []
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(keys, combo))
        r = setups_eval(piv, info, p)
        r = r[r['d'].isin(usable)]
        if not len(r):
            continue
        for topn in TOPN:
            # first triggers of the day (earliest bar, then highest relative volume)
            t = r.sort_values(['d', 'trig', 'rv'], ascending=[True, True, False]).groupby('d').head(topn)
            a, b = (t[t['d'] < cut], t[t['d'] >= cut]) if cut else (t, t.iloc[0:0])
            if len(a) < 40:
                continue
            da = a.groupby('d')['ret'].mean()
            rows.append({**p, 'topn': topn, 'sel': float(a['ret'].mean()), 'sel_days': int(a['d'].nunique()), 'sel_daypos': float((da > 0).mean() * 100),
                         'confirm': float(b['ret'].mean()) if len(b) else None, 'conf_n': int(len(b)), 'win': float((t['ret'] > 0).mean() * 100), 'n': int(len(t)),
                         'all': float(t['ret'].mean())})
    R = pd.DataFrame(rows)
    if not len(R):
        scan.log('intraday learn: no setups triggered')
        return
    R = R.sort_values('sel', ascending=False)
    try:
        old = json.load(open(OUT))
    except Exception:
        old = {}
    best = R.iloc[0]
    # strict: hundreds of rules are tried on few days, so demand a clear result on the unseen third and enough history
    edge = bool(best['sel'] > 0.1 and (best['confirm'] or -1) > 0.05 and best['conf_n'] >= 30 and len(usable) >= 40)
    rule = {k: (None if (isinstance(best[k], float) and np.isnan(best[k])) else (best[k].item() if hasattr(best[k], 'item') else best[k])) for k in keys + ['topn']}
    out = {'generated': scan.NOW.isoformat(timespec='minutes'), 'days': len(usable), 'from': usable[0], 'to': usable[-1], 'cut': cut, 'rule': rule, 'edge': edge,
           'stats': {'sel': round(best['sel'], 3), 'confirm': None if best['confirm'] is None else round(best['confirm'], 3), 'win': round(best['win'], 1), 'n': int(best['n']),
                     'conf_n': int(best['conf_n']), 'sel_daypos': round(best['sel_daypos'], 1)},
           'top5': [{**{k: (None if (isinstance(r_[k], float) and np.isnan(r_[k])) else r_[k]) for k in keys + ['topn']}, 'sel': round(r_['sel'], 3),
                     'confirm': None if r_['confirm'] is None or (isinstance(r_['confirm'], float) and np.isnan(r_['confirm'])) else round(r_['confirm'], 3)} for _, r_ in R.head(5).iterrows()],
           'tested': int(len(R)), 'cost': COST, 'history': old.get('history', [])[-30:] + [{'date': scan.NOW.date().isoformat(), 'days': len(usable), 'confirm': None if best['confirm'] is None else round(best['confirm'], 3), 'edge': edge}]}
    _, dm = universe()
    out['cand'], out['cand_day'] = candidates(B, {k: set(v) for k, v in dm.get('members', {}).items()}), days[-1]
    json.dump(out, open(OUT, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    scan.log(f'intraday learn: best {rule} sel {best["sel"]:.3f}% confirm {best["confirm"]}% edge {edge} ({len(R)} rules)')


if __name__ == '__main__':
    {'store': store, 'learn': learn}[sys.argv[1] if len(sys.argv) > 1 else 'store']()
