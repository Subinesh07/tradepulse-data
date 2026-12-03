"""Swing-trade prediction model for day / week / month holds.

For every liquid NSE stock and every past day it builds price/volume features (no look-ahead) and a label:
did the stock hit its target before its stop, buying at the NEXT day's open (what a person can actually do)?
A gradient-boosting model is trained on older data and tested walk-forward on the most recent months it never saw.
The out-of-sample results are published so the app can show how good the picks really were.
"""
import math, time
import numpy as np
import pandas as pd

HZ = {  # chosen by walk-forward research over 3 separate years (see research.py): (sessions, target ATR-mult or None, stop ATR-mult, top-k)
    'day': (1, 1.0, 1.0, 5),
    'week': (5, None, 1.8, 10),
    'month': (21, None, 3.0, 5),
}
FEATS = ['r1', 'r5', 'r21', 'r63', 'r126', 'd_hi20', 'd_hi250', 'd_lo20', 'c_s20', 'c_s50', 'c_s200', 's50_s200', 'rsi', 'rsi2', 'atrp',
         'vr5', 'vr1', 'rng', 'clv', 'gap', 'brk_age', 'ltv', 'rs126', 'rs21', 'mkt5', 'mkt_up', 'breadth', 'sec21', 'up_days10']
COST = {'day': 0.15, 'week': 0.25, 'month': 0.25}  # % round-trip charges (approx., delivery)


def tgt_stop(hz, atrp):
    H, tm, sm, k = HZ[hz]
    a = np.clip(atrp, 0.8, 8.0)
    return (a * tm if tm else np.full(np.shape(a), np.nan)), a * sm


def _rsi(c, p):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / p, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def features(df):
    o, h, l, c, v = (df[k].astype(float) for k in ('Open', 'High', 'Low', 'Close', 'Volume'))
    v = v.fillna(0)
    f = pd.DataFrame(index=df.index)
    for k in (1, 5, 21, 63, 126):
        f[f'r{k}'] = c / c.shift(k) - 1
    hi20, hi250, lo20 = h.rolling(20).max(), h.rolling(250, min_periods=120).max(), l.rolling(20).min()
    f['d_hi20'], f['d_hi250'], f['d_lo20'] = c / hi20 - 1, c / hi250 - 1, c / lo20 - 1
    s20, s50, s200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200, min_periods=120).mean()
    f['c_s20'], f['c_s50'], f['c_s200'], f['s50_s200'] = c / s20 - 1, c / s50 - 1, c / s200 - 1, s50 / s200 - 1
    f['rsi'], f['rsi2'] = _rsi(c, 14), _rsi(c, 2)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f['atrp'] = atr / c * 100
    va20 = v.rolling(20).mean().replace(0, np.nan)
    f['vr5'], f['vr1'] = np.log1p(v.rolling(5).mean() / va20), np.log1p(v / va20)
    f['rng'] = (h - l) / c
    f['clv'] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f['gap'] = o / c.shift() - 1
    brk = (c >= h.shift(1).rolling(20).max()).astype(float)
    grp = (brk == 1).cumsum()
    f['brk_age'] = brk.groupby(grp).cumcount().where(grp > 0, 60).clip(upper=60)
    f['ltv'] = np.log10((c * v).rolling(20).mean().clip(lower=1))
    f['up_days10'] = (c.diff() > 0).rolling(10).sum()
    f['tv'] = (c * v).rolling(20).mean() / 1e7  # ₹ Cr / day (for eligibility, not a feature)
    f['px'] = c
    return f


def labels(df, atrp):
    """Buy at next open; exit at target (if any), stop, or the close of the last holding session.
    Same-bar ties count as a stop (conservative). Returns {hz: (profit_flag, realised_return%)}."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    o, h, l, c = (df[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
    n = len(c)
    out = {}
    for hz, (H, tm, sm, k) in HZ.items():
        y, ret = np.full(n, np.nan), np.full(n, np.nan)
        m = n - 1 - H
        if m <= 0:
            out[hz] = (y, ret)
            continue
        T, S = tgt_stop(hz, np.nan_to_num(atrp[:m], nan=2.0))
        T = np.where(np.isnan(T), 1e9, T)
        e = o[1:m + 1]
        tp, sp = e * (1 + T / 100), e * (1 - S / 100)
        HW, LW = swv(h[1:], H)[:m], swv(l[1:], H)[:m]
        ht, ls = HW >= tp[:, None], LW <= sp[:, None]
        big = H + 5
        ti = np.where(ht.any(1), ht.argmax(1), big)
        si = np.where(ls.any(1), ls.argmax(1), big)
        win, lose = ti < si, (si <= ti) & (si < big)
        r = np.where(win, T, np.where(lose, -S, (c[H:H + m] / e - 1) * 100))
        ok = np.isfinite(e) & (e > 0)
        ret[:m] = np.where(ok, r, np.nan)
        y[:m] = np.where(ok, (r > COST[hz]).astype(float), np.nan)
        out[hz] = (y, ret)
    return out


def build_panel(prices, sectors, nifty, log, min_tv=1.0, min_px=10):
    t0 = time.time()
    frames = []
    for s, df in prices.items():
        if len(df) < 260:
            continue
        try:
            f = features(df)
            lab = labels(df, f['atrp'].values)
            for hz, (y, r) in lab.items():
                f[f'y_{hz}'], f[f'ret_{hz}'] = y, r
            f['s'] = s
            f['sec'] = sectors.get(s) or ''
            frames.append(f.iloc[200:])
        except Exception as e:
            log('WARN feat', s, e)
    P = pd.concat(frames)
    P.index.name = 'date'
    P = P.reset_index()
    P['date'] = pd.to_datetime(P['date']).dt.tz_localize(None).dt.normalize()
    # cross-sectional features
    P['rs126'] = P.groupby('date')['r126'].rank(pct=True)
    P['rs21'] = P.groupby('date')['r21'].rank(pct=True)
    P['breadth'] = P.groupby('date')['c_s50'].transform(lambda x: (x > 0).mean())
    sec_med = P[P['sec'] != ''].groupby(['date', 'sec'])['r21'].transform('median')
    P['sec21'] = (P['r21'] - sec_med).where(P['sec'] != '', 0).fillna(0)
    n = nifty.copy()
    n.index = pd.to_datetime(n.index).tz_localize(None).normalize()
    nc = n['Close'].astype(float)
    mk = pd.DataFrame({'mkt5': nc / nc.shift(5) - 1, 'mkt_up': (nc > nc.rolling(200).mean()).astype(float)})
    P = P.merge(mk, left_on='date', right_index=True, how='left')
    P[['mkt5', 'mkt_up']] = P[['mkt5', 'mkt_up']].ffill().fillna(0)
    P = P[(P['tv'] >= min_tv) & (P['px'] >= min_px)].replace([np.inf, -np.inf], np.nan)
    log(f'model: panel {len(P):,} rows, {P["s"].nunique()} stocks ({time.time() - t0:.0f}s)')
    return P


def _reg():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=1.0, random_state=1)


def train_and_score(P, log, fold_len=250, nfolds=3):
    """Walk-forward on `nfolds` separate yearly windows, then refit on all labelled data and score the latest day."""
    from sklearn.isotonic import IsotonicRegression
    dates = np.sort(P['date'].unique())
    last = dates[-1]
    res = {}
    for hz, (H, tm, sm, k) in HZ.items():
        t0 = time.time()
        col, ycol = f'ret_{hz}', f'y_{hz}'
        lab = P[P[col].notna()]
        ld = np.sort(lab['date'].unique())
        folds, preds = [], []
        for f in range(nfolds, 0, -1):
            if len(ld) < f * fold_len + 300:
                continue
            start, end = ld[-f * fold_len], (ld[-(f - 1) * fold_len] if f > 1 else ld[-1] + np.timedelta64(1, 'D'))
            tr = lab[lab['date'] < start - np.timedelta64(int(H * 1.6) + 2, 'D')]
            te = lab[(lab['date'] >= start) & (lab['date'] < end)]
            m = _reg().fit(tr[FEATS], tr[col].clip(-15, 25))
            te = te.assign(pr=m.predict(te[FEATS]))
            preds.append(te[['date', 'pr', col, ycol, 'breadth']])
            top = te.sort_values('pr', ascending=False).groupby('date').head(k)
            net = top[col] - COST[hz]
            daily = net.groupby(top['date']).mean()
            good = top[top['breadth'] > 0.5]
            folds.append({'from': str(pd.Timestamp(start).date()), 'to': str(pd.Timestamp(te['date'].max()).date()), 'net': round(float(net.mean()), 2),
                          'win': round(float((net > 0).mean() * 100), 1), 'base': round(float(te[col].mean() - COST[hz]), 2), 'trades': int(len(top)),
                          'net_healthy': round(float((good[col] - COST[hz]).mean()), 2) if len(good) > 50 else None,
                          'curve': [round(float(x), 1) for x in daily.cumsum().iloc[::max(1, len(daily) // 40)].tolist()]})
        allp = pd.concat(preds)
        win_map = IsotonicRegression(out_of_bounds='clip', y_min=0.05, y_max=0.95).fit(allp['pr'], allp[ycol])
        ret_map = IsotonicRegression(out_of_bounds='clip').fit(allp['pr'], allp[col] - COST[hz])
        nets = [f_['net'] for f_ in folds]
        oos = {'folds': folds, 'net': round(float(np.mean(nets)), 2), 'net_min': round(float(min(nets)), 2), 'k': k, 'H': H,
               'win': round(float(np.mean([f_['win'] for f_ in folds])), 1), 'edge': bool(min(nets) > 0),
               'healthy_min': min([f_['net_healthy'] for f_ in folds if f_['net_healthy'] is not None] or [None]) if any(f_['net_healthy'] is not None for f_ in folds) else None,
               'from': folds[0]['from'], 'to': folds[-1]['to'], 'trades': int(sum(f_['trades'] for f_ in folds))}
        mf = _reg().fit(lab[FEATS], lab[col].clip(-15, 25))
        cur = P[P['date'] == last].copy()
        cur['pr'] = mf.predict(cur[FEATS])
        cur['p'] = win_map.predict(cur['pr'])
        cur['er'] = ret_map.predict(cur['pr'])
        T, S = tgt_stop(hz, cur['atrp'].fillna(2.0).values)
        cur['T'], cur['S'] = T, S
        oos['edge_healthy'] = bool(oos['healthy_min'] is not None and oos['healthy_min'] > 0)
        oos['rule'] = 'always' if hz == 'day' else 'healthy'  # week/month: research shows profit only when >50% of stocks are above their 50-DMA
        res[hz] = {'oos': oos, 'cur': cur, 'k': k, 'breadth': round(float(cur['breadth'].iloc[0] * 100), 1) if len(cur) else None}
        log(f'model {hz}: folds net {nets} %/trade (k={k}), now breadth {res[hz]["breadth"]}% ({time.time() - t0:.0f}s)')
    return res


REASONS = [  # feature, condition, text
    ('d_hi20', lambda v: v >= -0.005, 'At or above its 20-day high (breakout)'),
    ('d_hi250', lambda v: v >= -0.05, 'Within 5% of its 52-week high'),
    ('vr1', lambda v: v >= math.log1p(1.8), 'Volume today {x}× the 20-day average'),
    ('vr5', lambda v: v >= math.log1p(1.4), 'Volume rising over the last 5 days'),
    ('rs126', lambda v: v >= 0.85, 'Stronger than {pct}% of NSE stocks over 6 months'),
    ('rs21', lambda v: v >= 0.85, 'Top {top}% performer over the last month'),
    ('c_s50', lambda v: v > 0, 'Above its 50-day average'),
    ('s50_s200', lambda v: v > 0, '50-day average above the 200-day (uptrend)'),
    ('rsi2', lambda v: v <= 15, 'Short-term oversold (2-day RSI) inside an uptrend — pullback entry'),
    ('clv', lambda v: v >= 0.8, 'Closed near the day’s high (buyers in control)'),
    ('sec21', lambda v: v >= 0.05, 'Beating its sector by {sec}% this month'),
]
RISKS = [
    ('rsi', lambda v: v >= 78, 'RSI {rsi}: overheated, sharp pullbacks are common'),
    ('atrp', lambda v: v >= 6, 'Very volatile: ~{atr}% a day'),
    ('c_s200', lambda v: v < 0, 'Still below its 200-day average'),
    ('gap', lambda v: v >= 0.04, 'Gapped up {gap}% today — chasing risk'),
    ('mkt_up', lambda v: v < 0.5, 'Nifty is below its 200-day average (weak market)'),
]


def explain(row):
    why, risk = [], []
    for k, cond, txt in REASONS:
        v = row.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)) and cond(v):
            why.append(txt.format(x=f'{math.expm1(row.get("vr1", 0)):.1f}', pct=int(row.get('rs126', 0) * 100), top=max(1, int((1 - row.get('rs21', 0)) * 100)), sec=f'{row.get("sec21", 0) * 100:.0f}'))
    for k, cond, txt in RISKS:
        v = row.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)) and cond(v):
            risk.append(txt.format(rsi=f'{row.get("rsi", 0):.0f}', atr=f'{row.get("atrp", 0):.1f}', gap=f'{row.get("gap", 0) * 100:.1f}'))
    return why[:5], risk[:3]


def picks(res, names, series, sectors, nfl, max_per_sector=2):
    out = {}
    for hz, R in res.items():
        k, O = R['k'], R['oos']
        healthy = (R['breadth'] or 0) > 50
        cur = R['cur'].sort_values('pr', ascending=False)
        rows, per = [], {}
        for _, r in cur.iterrows():
            sec = r['sec'] or 'Other'
            if per.get(sec, 0) >= max_per_sector and sec != 'Other':
                continue
            per[sec] = per.get(sec, 0) + 1
            why, risk = explain(r.to_dict())
            if nfl.get(r['s'], 0) >= 3:
                risk.append(f'{nfl[r["s"]]} red flags in the fundamentals checklist')
            if series.get(r['s']) in ('BE', 'BZ'):
                risk.append(f'{series[r["s"]]} series: trade-to-trade, delivery only')
            top = len(rows) < k
            act = top and (O['edge'] and r['er'] > 0 if O['rule'] == 'always' else O['edge_healthy'] and healthy)
            rows.append({'rank': len(rows) + 1, 'top': top, 'act': bool(act), 'grade': 'A' if act else 'B', 's': r['s'], 'n': names.get(r['s'], r['s']), 'sec': r['sec'],
                         'ser': series.get(r['s'], 'EQ'), 'px': round(float(r['px']), 2), 'p': round(float(r['p']) * 100), 'er': round(float(r['er']), 2),
                         'T': None if np.isnan(r['T']) else round(float(r['T']), 2), 'S': round(float(r['S']), 2),
                         'atrp': round(float(r['atrp']), 2), 'rsi': round(float(r['rsi'])), 'tv': round(float(r['tv']), 1), 'why': why, 'risk': risk,
                         'r5': round(float(r['r5']) * 100, 1), 'r21': round(float(r['r21']) * 100, 1)})
            if len(rows) >= k * 2:
                break
        out[hz] = rows
    return out
