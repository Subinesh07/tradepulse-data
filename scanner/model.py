"""Swing-trade prediction model for day / week / month holds.

For every liquid NSE stock and every past day it builds price/volume features (no look-ahead) and a label:
did the stock hit its target before its stop, buying at the NEXT day's open (what a person can actually do)?
A gradient-boosting model is trained on older data and tested walk-forward on the most recent months it never saw.
The out-of-sample results are published so the app can show how good the picks really were.
"""
import math, time
import numpy as np
import pandas as pd

import json, os
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'config.json')
DEFAULT = {  # starting rules from the Dec-2026 research; learn.py re-tests and may replace them every week
    'day': {'H': 1, 'tm': 1.0, 'sm': 1.0, 'trm': None, 'k': 5, 'filter': 'all', 'hl': None, 'gap': None},
    'week': {'H': 5, 'tm': None, 'sm': 1.8, 'trm': None, 'k': 10, 'filter': 'breadth50', 'hl': None, 'gap': None},
    'month': {'H': 21, 'tm': None, 'sm': 3.0, 'trm': None, 'k': 5, 'filter': 'breadth50', 'hl': None, 'gap': None},
}


def load_cfg():
    cfg = {hz: dict(v) for hz, v in DEFAULT.items()}
    try:
        with open(CFG_PATH) as f:
            c = json.load(f)
        for hz in cfg:
            if hz in c.get('rules', {}):
                cfg[hz].update({k: v for k, v in c['rules'][hz].items() if k in cfg[hz]})
    except Exception:
        pass
    return cfg


CFG = load_cfg()
HZ = {hz: (v['H'], v['tm'], v['sm'], v['k']) for hz, v in CFG.items()}
FEATS = ['r1', 'r5', 'r21', 'r63', 'r126', 'd_hi20', 'd_hi250', 'd_lo20', 'c_s20', 'c_s50', 'c_s200', 's50_s200', 'rsi', 'rsi2', 'atrp',
         'vr5', 'vr1', 'rng', 'clv', 'gap', 'brk_age', 'ltv', 'rs126', 'rs21', 'mkt5', 'mkt_up', 'breadth', 'sec21', 'up_days10']
COST = {'day': 0.15, 'week': 0.25, 'month': 0.25}  # % round-trip charges (approx., delivery)


def geo_pct(g, atrp):
    """ATR-multiples -> target / stop / trailing-stop in % of entry (nan = not used)."""
    a = np.clip(np.nan_to_num(np.asarray(atrp, dtype=float), nan=2.0), 0.8, 8.0)
    f = lambda m: a * m if m else np.full(np.shape(a), np.nan)
    return f(g.get('tm')), f(g.get('sm')), f(g.get('trm'))


def tgt_stop(hz, atrp):
    T, S, _ = geo_pct(CFG[hz], atrp)
    return T, S


def simulate(OW, HW, LW, CW, T, S, TR=None):
    """Realistic exits. Row i = one trade: windows of H sessions starting at the entry session (entry = its open).
    Each session: a gap through the stop/target exits at the OPEN (not at the level); then stop is checked before
    target (conservative); a trailing stop rises with the highest high of earlier sessions. Else exit at the last close.
    Returns (return %, kind) with kind 1=target 2=stop 3=time."""
    m, H = OW.shape
    e = OW[:, 0]
    nan2inf = lambda x: np.where(np.isnan(x), np.inf, x)
    T, S = nan2inf(np.asarray(T, float)), nan2inf(np.asarray(S, float))
    tp, sp = e * (1 + T / 100), np.where(np.isinf(S), -np.inf, e * (1 - S / 100))
    trl = None if TR is None or np.all(np.isnan(TR)) else nan2inf(np.asarray(TR, float))
    done, px, kind = np.zeros(m, bool), np.full(m, np.nan), np.zeros(m, np.int8)
    runmax = e.copy()
    for j in range(H):
        stop = sp if trl is None else np.maximum(sp, np.where(np.isinf(trl), -np.inf, runmax * (1 - trl / 100)))
        if j > 0:
            o = OW[:, j]
            g = ~done & (o <= stop); px[g], kind[g], done = o[g], 2, done | g
            g = ~done & (o >= tp); px[g], kind[g], done = o[g], 1, done | g
        g = ~done & (LW[:, j] <= stop); px[g], kind[g], done = stop[g], 2, done | g
        g = ~done & (HW[:, j] >= tp); px[g], kind[g], done = tp[g], 1, done | g
        runmax = np.maximum(runmax, HW[:, j])
    g = ~done; px[g], kind[g] = CW[g, H - 1], 3
    return (px / e - 1) * 100, kind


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


def labels(df, atrp, geoms):
    """For every day t: buy at the open of t+1 and trade geometry g. Returns {name: realised return % (nan at the end)}."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    o, h, l, c = (df[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
    n = len(c)
    out = {}
    for name, g in geoms.items():
        H = g['H']
        ret = np.full(n, np.nan)
        m = n - H
        if m > 1:
            m -= 1
            W = [swv(x[1:], H)[:m] for x in (o, h, l, c)]
            T, S, TR = geo_pct(g, atrp[:m])
            r, _ = simulate(*W, T, S, TR)
            ok = np.isfinite(W[0][:, 0]) & (W[0][:, 0] > 0)
            ret[:m] = np.where(ok, r, np.nan)
        out[name] = ret
    return out


def build_panel(prices, sectors, nifty, log, min_tv=1.0, min_px=10, geoms=None):
    geoms = geoms or {hz: CFG[hz] for hz in CFG}
    t0 = time.time()
    frames = []
    for s, df in prices.items():
        if len(df) < 260:
            continue
        try:
            f = features(df)
            for name, r in labels(df, f['atrp'].values, geoms).items():
                f[f'ret_{name}'] = r
            f['gapn'] = (df['Open'].astype(float).shift(-1) / df['Close'].astype(float) - 1) * 100  # next open vs signal close (entry-rule only, never a feature)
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


def weights(dates, hl):
    if not hl:
        return None
    age = (dates.max() - dates).dt.days.values
    return 0.5 ** (age / hl)


def tradable(df, hz, cfg=None):
    """Rows a person could actually take under the rule: market filter + 'skip if it opens too far above the signal close'."""
    c = cfg or CFG[hz]
    m = np.ones(len(df), bool)
    if c.get('filter') == 'breadth50':
        m &= df['breadth'].values > 0.5
    if c.get('gap') is not None:
        m &= ~(df['gapn'].values > c['gap'])
    return m


def train_and_score(P, log, fold_len=250, nfolds=3):
    """Walk-forward on separate yearly windows (each model only sees data before its test year),
    then refit on everything (most recent data weighted most if the rule says so) and score the latest day."""
    from sklearn.isotonic import IsotonicRegression
    dates = np.sort(P['date'].unique())
    last = dates[-1]
    res = {}
    for hz, cfg in CFG.items():
        t0 = time.time()
        H, k, col = cfg['H'], cfg['k'], f'ret_{hz}'
        lab = P[P[col].notna()]
        ld = np.sort(lab['date'].unique())
        nf = max(1, min(nfolds, (len(ld) - 250) // fold_len))
        folds, preds = [], []
        for f in range(nf, 0, -1):
            start, end = ld[-f * fold_len], (ld[-(f - 1) * fold_len] if f > 1 else ld[-1] + np.timedelta64(1, 'D'))
            tr = lab[lab['date'] < start - np.timedelta64(int(H * 1.6) + 2, 'D')]
            te = lab[(lab['date'] >= start) & (lab['date'] < end)]
            m = _reg().fit(tr[FEATS], tr[col].clip(-15, 25), sample_weight=weights(tr['date'], cfg['hl']))
            te = te.assign(pr=m.predict(te[FEATS]))
            te = te[tradable(te, hz)]
            preds.append(te[['date', 'pr', col]])
            top = te.sort_values('pr', ascending=False).groupby('date').head(k)
            net = top[col] - COST[hz]
            daily = net.groupby(top['date']).mean()
            folds.append({'from': str(pd.Timestamp(start).date()), 'to': str(pd.Timestamp(lab['date'][lab['date'] < end].max()).date()), 'net': round(float(net.mean()), 2) if len(net) else 0.0,
                          'win': round(float((net > 0).mean() * 100), 1) if len(net) else 0.0, 'base': round(float(te[col].mean() - COST[hz]), 2) if len(te) else 0.0,
                          'trades': int(len(top)), 'days': int(top['date'].nunique()),
                          'curve': [round(float(x), 1) for x in daily.cumsum().iloc[::max(1, len(daily) // 40)].tolist()]})
        allp = pd.concat(preds)
        win_map = IsotonicRegression(out_of_bounds='clip', y_min=0.05, y_max=0.95).fit(allp['pr'], (allp[col] > COST[hz]).astype(float))
        ret_map = IsotonicRegression(out_of_bounds='clip').fit(allp['pr'], allp[col] - COST[hz])
        nets = [f_['net'] for f_ in folds]
        oos = {'folds': folds, 'net': round(float(np.mean(nets)), 2), 'net_min': round(float(min(nets)), 2), 'k': k, 'H': H,
               'win': round(float(np.mean([f_['win'] for f_ in folds])), 1), 'edge': bool(min(nets) > 0),
               'from': folds[0]['from'], 'to': folds[-1]['to'], 'trades': int(sum(f_['trades'] for f_ in folds)),
               'rule': cfg['filter'], 'gap': cfg['gap'], 'geom': {x: cfg[x] for x in ('tm', 'sm', 'trm')}, 'hl': cfg['hl']}
        mf = _reg().fit(lab[FEATS], lab[col].clip(-15, 25), sample_weight=weights(lab['date'], cfg['hl']))
        cur = P[P['date'] == last].copy()
        cur['pr'] = mf.predict(cur[FEATS])
        cur['p'] = win_map.predict(cur['pr'])
        cur['er'] = ret_map.predict(cur['pr'])
        T, S, TR = geo_pct(cfg, cur['atrp'].values)
        cur['T'], cur['S'], cur['TR'] = T, S, TR
        br = round(float(cur['breadth'].iloc[0] * 100), 1) if len(cur) else None
        oos['healthy_now'] = cfg['filter'] != 'breadth50' or (br or 0) > 50
        res[hz] = {'oos': oos, 'cur': cur, 'k': k, 'breadth': br}
        log(f'model {hz}: folds net {nets} %/trade (k={k}, rule {cfg}), breadth {br}% ({time.time() - t0:.0f}s)')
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
        cfg = CFG[hz]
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
            act = bool(top and O['edge'] and O['healthy_now'] and r['er'] > 0 and not O.get('cool'))
            rows.append({'rank': len(rows) + 1, 'top': top, 'act': bool(act), 'grade': 'A' if act else 'B', 's': r['s'], 'n': names.get(r['s'], r['s']), 'sec': r['sec'],
                         'ser': series.get(r['s'], 'EQ'), 'px': round(float(r['px']), 2), 'p': round(float(r['p']) * 100), 'er': round(float(r['er']), 2),
                         'T': None if np.isnan(r['T']) else round(float(r['T']), 2), 'S': None if np.isnan(r['S']) else round(float(r['S']), 2),
                         'TR': None if np.isnan(r['TR']) else round(float(r['TR']), 2), 'gap': cfg['gap'], 'H': cfg['H'],
                         'atrp': round(float(r['atrp']), 2), 'rsi': round(float(r['rsi'])), 'tv': round(float(r['tv']), 1), 'why': why, 'risk': risk,
                         'r5': round(float(r['r5']) * 100, 1), 'r21': round(float(r['r21']) * 100, 1)})
            if len(rows) >= k * 2:
                break
        out[hz] = rows
    return out
