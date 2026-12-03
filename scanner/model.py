"""Swing-trade prediction model for day / week / month holds.

For every liquid NSE stock and every past day it builds price/volume features (no look-ahead) and a label:
did the stock hit its target before its stop, buying at the NEXT day's open (what a person can actually do)?
A gradient-boosting model is trained on older data and tested walk-forward on the most recent months it never saw.
The out-of-sample results are published so the app can show how good the picks really were.
"""
import math, time
import numpy as np
import pandas as pd

HZ = {  # name: (holding sessions, target ATR-mult, target min/max %, stop ATR-mult, stop min/max %)
    'day': (1, 0.8, 1.5, 4.0, 0.6, 1.0, 3.0),
    'week': (5, 1.6, 3.0, 8.0, 1.0, 2.0, 5.0),
    'month': (21, 3.0, 6.0, 15.0, 1.6, 4.0, 9.0),
}
FEATS = ['r1', 'r5', 'r21', 'r63', 'r126', 'd_hi20', 'd_hi250', 'd_lo20', 'c_s20', 'c_s50', 'c_s200', 's50_s200', 'rsi', 'rsi2', 'atrp',
         'vr5', 'vr1', 'rng', 'clv', 'gap', 'brk_age', 'ltv', 'rs126', 'rs21', 'mkt5', 'mkt_up', 'breadth', 'sec21', 'up_days10']
COST = {'day': 0.15, 'week': 0.25, 'month': 0.25}  # % round-trip charges (approx., delivery)


def tgt_stop(hz, atrp):
    h, ta, tmin, tmax, sa, smin, smax = HZ[hz]
    return np.clip(ta * atrp, tmin, tmax), np.clip(sa * atrp, smin, smax)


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
    """Enter at next open; over the holding window, did the high reach target before the low reached stop?
    Same-bar ties count as a loss (conservative). Vectorised with sliding windows."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    o, h, l, c = (df[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
    n = len(c)
    out = {}
    for hz, cfg in HZ.items():
        H = cfg[0]
        y, ret = np.full(n, np.nan), np.full(n, np.nan)
        m = n - 1 - H  # signal days with a full window
        if m <= 0:
            out[hz] = (y, ret)
            continue
        T, S = tgt_stop(hz, np.nan_to_num(atrp[:m], nan=2.0))
        e = o[1:m + 1]
        tp, sp = e * (1 + T / 100), e * (1 - S / 100)
        HW, LW = swv(h[1:], H)[:m], swv(l[1:], H)[:m]
        ht, ls = HW >= tp[:, None], LW <= sp[:, None]
        big = H + 5
        ti = np.where(ht.any(1), ht.argmax(1), big)
        si = np.where(ls.any(1), ls.argmax(1), big)
        win = ti < si
        lose = (si <= ti) & (si < big)
        r = np.where(win, T, np.where(lose, -S, (c[H:H + m] / e - 1) * 100))
        ok = np.isfinite(e) & (e > 0)
        y[:m] = np.where(ok, win.astype(float), np.nan)
        ret[:m] = np.where(ok, r, np.nan)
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


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=400, l2_regularization=1.0, random_state=7)


def train_and_score(P, log, test_days=125, topk=10):
    """Walk-forward test on the last `test_days` sessions, then refit on everything with known labels and score the latest day."""
    from sklearn.isotonic import IsotonicRegression
    dates = np.sort(P['date'].unique())
    last = dates[-1]
    res = {}
    for hz, cfg in HZ.items():
        t0 = time.time()
        H = cfg[0]
        lab = P[P[f'y_{hz}'].notna()]
        ldates = np.sort(lab['date'].unique())
        cut = ldates[-test_days] if len(ldates) > test_days + 250 else ldates[int(len(ldates) * 0.75)]
        gap_end = ldates[max(0, list(ldates).index(cut) - H - 1)]
        tr, te = lab[lab['date'] <= gap_end], lab[lab['date'] >= cut]
        m = _model().fit(tr[FEATS], tr[f'y_{hz}'])
        p = m.predict_proba(te[FEATS])[:, 1]
        te = te.assign(p=p)
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.02, y_max=0.95).fit(p, te[f'y_{hz}'])
        # top-k per day, out of sample
        top = te.sort_values('p', ascending=False).groupby('date').head(topk)
        daily = top.groupby('date').agg(hit=(f'y_{hz}', 'mean'), ret=(f'ret_{hz}', 'mean'))
        base_hit, base_ret = te[f'y_{hz}'].mean() * 100, te[f'ret_{hz}'].mean()
        net = top[f'ret_{hz}'] - COST[hz]
        oos = {'from': str(pd.Timestamp(cut).date()), 'to': str(pd.Timestamp(te['date'].max()).date()), 'days': int(daily.shape[0]),
               'top_hit': round(float(top[f'y_{hz}'].mean() * 100), 1), 'top_ret': round(float(top[f'ret_{hz}'].mean()), 2), 'top_net': round(float(net.mean()), 2),
               'top_win': round(float((top[f'ret_{hz}'] > 0).mean() * 100), 1), 'base_hit': round(float(base_hit), 1), 'base_ret': round(float(base_ret), 2),
               'pos_days': round(float((daily['ret'] > 0).mean() * 100), 1), 'trades': int(len(top)),
               'curve': [round(float(x), 2) for x in daily['ret'].sub(COST[hz]).cumsum().iloc[::max(1, len(daily) // 60)].tolist()]}
        # refit on all labelled data, score the latest day
        mf = _model().fit(lab[FEATS], lab[f'y_{hz}'])
        cur = P[P['date'] == last].copy()
        raw = mf.predict_proba(cur[FEATS])[:, 1]
        cur['p'] = iso.predict(raw)
        T, S = tgt_stop(hz, cur['atrp'].fillna(2.0).values)
        cur['T'], cur['S'] = T, S
        cur['ev'] = cur['p'] * cur['T'] - (1 - cur['p']) * cur['S'] - COST[hz]
        # explain: which features push this stock up (simple: compare to the day's median, signed by global importance proxy)
        res[hz] = {'oos': oos, 'cur': cur, 'base': round(float(lab[f'y_{hz}'].mean() * 100), 1), 'model': mf, 'iso': iso}
        log(f'model {hz}: OOS top{topk} hit {oos["top_hit"]}% (base {oos["base_hit"]}%), avg {oos["top_ret"]}%/trade net {oos["top_net"]}% ({time.time() - t0:.0f}s)')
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


def picks(res, names, series, sectors, nfl, topn=15, max_per_sector=2):
    out = {}
    for hz, R in res.items():
        cur = R['cur']
        cur = cur[cur['ev'] > 0].sort_values('ev', ascending=False)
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
            grade = 'A' if r['p'] * 100 >= R['base'] + 5 and r['ev'] >= 0.3 else 'B'
            rows.append({'grade': grade, 's': r['s'], 'n': names.get(r['s'], r['s']), 'sec': r['sec'], 'ser': series.get(r['s'], 'EQ'), 'px': round(float(r['px']), 2),
                         'p': round(float(r['p']) * 100), 'T': round(float(r['T']), 2), 'S': round(float(r['S']), 2), 'ev': round(float(r['ev']), 2),
                         'atrp': round(float(r['atrp']), 2), 'rsi': round(float(r['rsi'])), 'tv': round(float(r['tv']), 1), 'why': why, 'risk': risk,
                         'r5': round(float(r['r5']) * 100, 1), 'r21': round(float(r['r21']) * 100, 1)})
            if len(rows) >= topn:
                break
        out[hz] = rows
    return out
