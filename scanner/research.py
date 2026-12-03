#!/usr/bin/env python3
"""Research: which trade geometry / model target / market filter actually makes money after charges?
Walk-forward over several separate test folds on 5 years of NSE data. Writes data/research.json."""
import json, os, sys, time, math
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan, model as M

OUT = os.path.join(scan.DATA, 'research.json')
GEOMS = {  # horizon: list of (name, H, target ATR-mult or None for pure hold, stop ATR-mult or None)
    'day': [('d_tight', 1, 0.8, 0.6), ('d_even', 1, 1.0, 1.0), ('d_wide', 1, 1.5, 1.2), ('d_hold', 1, None, None), ('d_stop_only', 1, None, 1.2)],
    'week': [('w_base', 5, 1.6, 1.0), ('w_wide', 5, 2.5, 1.5), ('w_trend', 5, 3.5, 1.5), ('w_hold', 5, None, None), ('w_stop_only', 5, None, 1.8)],
    'month': [('m_base', 21, 3.0, 1.6), ('m_wide', 21, 5.0, 2.5), ('m_hold', 21, None, None), ('m_stop_only', 21, None, 3.0)],
}
COST = 0.25


def label_geom(df, atrp, H, tm, sm):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    o, h, l, c = (df[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
    n = len(c); m = n - 1 - H
    y, ret = np.full(n, np.nan), np.full(n, np.nan)
    if m <= 0:
        return y, ret
    a = np.nan_to_num(atrp[:m], nan=2.0)
    e = o[1:m + 1]
    T = a * tm if tm else np.full(m, 1e9)
    S = a * sm if sm else np.full(m, 1e9)
    tp, sp = e * (1 + T / 100), e * (1 - S / 100)
    HW, LW = swv(h[1:], H)[:m], swv(l[1:], H)[:m]
    ht, ls = HW >= tp[:, None], LW <= sp[:, None]
    big = H + 5
    ti = np.where(ht.any(1), ht.argmax(1), big); si = np.where(ls.any(1), ls.argmax(1), big)
    win = ti < si; lose = (si <= ti) & (si < big)
    r = np.where(win, T, np.where(lose, -S, (c[H:H + m] / e - 1) * 100))
    ok = np.isfinite(e) & (e > 0)
    ret[:m] = np.where(ok, r, np.nan)
    y[:m] = np.where(ok, (r > COST).astype(float), np.nan)
    return y, ret


def main():
    t0 = time.time()
    uni = scan.get_universe()
    prices = scan.download_prices([u['s'] for u in uni], period='5y')
    nifty = scan.yseries('^NSEI', '5y')
    secs = {u['s']: u['sec'] for u in uni}
    scan.log(f'research: {len(prices)} stocks ({time.time() - t0:.0f}s)')
    frames = []
    for s, df in prices.items():
        if len(df) < 300:
            continue
        f = M.features(df)
        a = f['atrp'].values
        for hz, gl in GEOMS.items():
            for g, H, tm, sm in gl:
                y, r = label_geom(df, a, H, tm, sm)
                f[f'ret_{g}'] = r
        f['s'] = s; f['sec'] = secs.get(s) or ''
        frames.append(f.iloc[200:])
    P = pd.concat(frames); P.index.name = 'date'; P = P.reset_index()
    P['date'] = pd.to_datetime(P['date']).dt.tz_localize(None).dt.normalize()
    P['rs126'] = P.groupby('date')['r126'].rank(pct=True); P['rs21'] = P.groupby('date')['r21'].rank(pct=True)
    P['breadth'] = P.groupby('date')['c_s50'].transform(lambda x: (x > 0).mean())
    sm_ = P[P['sec'] != ''].groupby(['date', 'sec'])['r21'].transform('median')
    P['sec21'] = (P['r21'] - sm_).where(P['sec'] != '', 0).fillna(0)
    n = nifty.copy(); n.index = pd.to_datetime(n.index).tz_localize(None).normalize(); nc = n['Close'].astype(float)
    mk = pd.DataFrame({'mkt5': nc / nc.shift(5) - 1, 'mkt_up': (nc > nc.rolling(200).mean()).astype(float)})
    P = P.merge(mk, left_on='date', right_index=True, how='left'); P[['mkt5', 'mkt_up']] = P[['mkt5', 'mkt_up']].ffill().fillna(0)
    P = P[(P['tv'] >= 1) & (P['px'] >= 10)].replace([np.inf, -np.inf], np.nan)
    scan.log(f'research: panel {len(P):,} rows ({time.time() - t0:.0f}s)')
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    dates = np.sort(P['date'].unique())
    folds = [dates[-750], dates[-500], dates[-250]]  # three yearly-ish test windows of ~250 sessions... trimmed below
    results = []
    for hz, gl in GEOMS.items():
        for g, H, tm, sm in gl:
            col = f'ret_{g}'
            L = P[P[col].notna()]
            for fi, start in enumerate(folds):
                end_idx = list(dates).index(start) + 250
                end = dates[min(end_idx, len(dates) - 1)]
                tr = L[L['date'] < start - pd.Timedelta(days=int(H * 1.6) + 2)]
                te = L[(L['date'] >= start) & (L['date'] < end)]
                if len(tr) < 50000 or len(te) < 5000:
                    continue
                Xtr, Xte = tr[M.FEATS], te[M.FEATS]
                yr = tr[col].clip(-15, 25)
                reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=1.0, random_state=1).fit(Xtr, yr)
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=1.0, random_state=1).fit(Xtr, (tr[col] > COST).astype(int))
                te = te.assign(pr=reg.predict(Xte), pc=clf.predict_proba(Xte)[:, 1])
                base = te[col].mean() - COST
                for score in ('pr', 'pc'):
                    for flt in ('all', 'mkt_up', 'breadth50'):
                        T2 = te if flt == 'all' else te[te['mkt_up'] > 0.5] if flt == 'mkt_up' else te[te['breadth'] > 0.5]
                        for k in (5, 10):
                            top = T2.sort_values(score, ascending=False).groupby('date').head(k)
                            if len(top) < 100:
                                continue
                            net = top[col] - COST
                            results.append({'hz': hz, 'geom': g, 'fold': fi, 'from': str(pd.Timestamp(start).date()), 'to': str(pd.Timestamp(end).date()), 'score': score, 'filter': flt, 'k': k,
                                            'net': round(float(net.mean()), 3), 'win': round(float((net > 0).mean() * 100), 1), 'n': int(len(top)),
                                            'days': int(top['date'].nunique()), 'base': round(float(base), 3)})
                scan.log(f'research {hz} {g} fold {fi} done ({time.time() - t0:.0f}s)')
    R = pd.DataFrame(results)
    agg = R.groupby(['hz', 'geom', 'score', 'filter', 'k']).agg(net_mean=('net', 'mean'), net_min=('net', 'min'), win=('win', 'mean'), folds=('fold', 'nunique'), n=('n', 'sum'), days=('days', 'sum'), base=('base', 'mean')).reset_index()
    agg = agg[agg['folds'] >= 2].sort_values(['hz', 'net_min'], ascending=[True, False])
    best = {hz: agg[agg['hz'] == hz].head(8).to_dict('records') for hz in GEOMS}
    json.dump({'generated': scan.NOW.isoformat(timespec='minutes'), 'best': best, 'all': R.to_dict('records'), 'log': scan.LOG[-30:]}, open(OUT, 'w'), indent=0, default=float)
    scan.log(f'research done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
