#!/usr/bin/env python3
"""Weekly self-tuning: the app re-tests its own entry and exit rules on fresh data and learns from where its picks lost.

For each horizon it tries many rules (target/stop sizes, trailing stops, time exits, market-health filter,
'skip if it opens too high', how many picks a day, and weighting recent data more) on 3 separate yearly test windows.
Each model only ever sees data from before its test window.
To avoid fooling itself, a rule is CHOSEN on the two older windows and CONFIRMED on the newest one it was not chosen on.
A new rule replaces the current one only if it also wins on that confirmation year. Writes data/config.json."""
import json, os, sys, time, itertools
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan, model as M

OUT = os.path.join(scan.DATA, 'config.json')
G = lambda H, tm, sm, trm=None: {'H': H, 'tm': tm, 'sm': sm, 'trm': trm}
GEOMS = {
    'day': {'d1': G(1, 1.0, 1.0), 'd2': G(1, 0.8, 0.6), 'd3': G(1, 1.5, 1.2), 'd4': G(1, None, 1.2), 'd5': G(1, 1.2, 0.8)},
    'week': {'w1': G(5, None, 1.8), 'w2': G(5, 2.5, 1.5), 'w3': G(5, None, 1.5, 2.0), 'w4': G(5, None, 2.0, 2.5), 'w5': G(5, 3.5, 1.5), 'w6': G(5, None, 2.5, 1.5)},
    'month': {'m1': G(21, None, 3.0), 'm2': G(21, None, 3.0, 3.0), 'm3': G(21, None, 2.5, 4.0), 'm4': G(21, 5.0, 2.5), 'm5': G(21, None, 4.0, 2.5)},
}
GAPS = {'day': [None, 1.0, 2.0], 'week': [None, 2.0, 4.0], 'month': [None, 3.0, 6.0]}
KS = {'day': [3, 5, 10], 'week': [5, 10], 'month': [5, 10]}
FILTERS = ['all', 'breadth50']
HLS = [None, 365]
FOLD = 250


def lessons(top, col, cost):
    """Where did the chosen rule's test-period picks lose? Bucket by simple conditions."""
    t = top.assign(net=top[col] - cost)
    buckets = {
        'opened >2% above the signal close': t['gapn'] > 2, 'opened below the signal close': t['gapn'] < 0,
        'RSI above 75 (overheated)': t['rsi'] > 75, 'RSI below 40': t['rsi'] < 40,
        'very volatile (ATR > 5%)': t['atrp'] > 5, 'calm (ATR < 2%)': t['atrp'] < 2,
        'weak market (Nifty below 200-day)': t['mkt_up'] < 0.5, 'healthy market (>60% stocks above 50-day)': t['breadth'] > 0.6,
        'already up >25% in a month': t['r21'] > 0.25, 'fell >10% last week': t['r5'] < -0.10,
        'big volume spike (>3× avg)': t['vr1'] > np.log1p(3), 'below its 200-day average': t['c_s200'] < 0,
    }
    base = float(t['net'].mean())
    out = []
    for name, m in buckets.items():
        if m.sum() >= 60:
            out.append({'when': name, 'n': int(m.sum()), 'avg': round(float(t.loc[m, 'net'].mean()), 2), 'win': round(float((t.loc[m, 'net'] > 0).mean() * 100), 1)})
    out.sort(key=lambda x: x['avg'])
    return {'base': round(base, 2), 'worst': [x for x in out if x['avg'] < base][:4], 'best': [x for x in out[::-1] if x['avg'] > base][:3]}


def main():
    t0 = time.time()
    uni = scan.get_universe()
    prices = scan.download_prices([u['s'] for u in uni], period='5y')
    nifty = scan.yseries('^NSEI', '5y')
    secs = {u['s']: u['sec'] for u in uni}
    allg = {name: g for hz in GEOMS for name, g in GEOMS[hz].items()}
    allg.update({f'cur_{hz}': {x: M.CFG[hz][x] for x in ('H', 'tm', 'sm', 'trm')} for hz in GEOMS})
    P = M.build_panel(prices, secs, nifty, scan.log, geoms=allg)
    del prices
    scan.log(f'learn: panel ready ({time.time() - t0:.0f}s)')
    try:
        old = json.load(open(OUT))
    except Exception:
        old = {}
    rules, report = dict(old.get('rules', {})), {}
    for hz in GEOMS:
        cost = M.COST[hz]
        cur = M.CFG[hz]
        cand_g = dict(GEOMS[hz]); cand_g[f'cur_{hz}'] = allg[f'cur_{hz}']
        rows = []  # one row per (geom, hl, filter, gap, k, fold)
        keep = {}
        for gname, g in cand_g.items():
            col = f'ret_{gname}'
            lab = P[P[col].notna()]
            ld = np.sort(lab['date'].unique())
            for hl in HLS:
                for fi in range(3):
                    f = 3 - fi
                    start = ld[-f * FOLD]
                    end = ld[-(f - 1) * FOLD] if f > 1 else ld[-1] + np.timedelta64(1, 'D')
                    tr = lab[lab['date'] < start - np.timedelta64(int(g['H'] * 1.6) + 2, 'D')]
                    te = lab[(lab['date'] >= start) & (lab['date'] < end)]
                    if len(tr) < 50000:
                        continue
                    m = M._reg().fit(tr[M.FEATS], tr[col].clip(-15, 25), sample_weight=M.weights(tr['date'], hl))
                    te = te.assign(pr=m.predict(te[M.FEATS]))
                    for flt, gap, k in itertools.product(FILTERS, GAPS[hz], KS[hz]):
                        c = {'filter': flt, 'gap': gap}
                        T2 = te[M.tradable(te, hz, c)]
                        top = T2.sort_values('pr', ascending=False).groupby('date').head(k)
                        if len(top) < 40:
                            continue
                        net = top[col] - cost
                        key = (gname, hl, flt, gap, k)
                        rows.append({'g': gname, 'hl': hl or 0, 'filter': flt, 'gap': gap if gap is not None else -1, 'k': k, 'fold': fi,
                                     'net': float(net.mean()), 'win': float((net > 0).mean() * 100), 'n': int(len(top)), 'days': int(top['date'].nunique())})
                        keep.setdefault(key, []).append(top[['date', col, 'gapn', 'rsi', 'atrp', 'mkt_up', 'breadth', 'r21', 'r5', 'vr1', 'c_s200']].rename(columns={col: 'ret'}))
                scan.log(f'learn {hz} {gname} hl={hl} ({time.time() - t0:.0f}s)')
        R = pd.DataFrame(rows)
        piv = R.pivot_table(index=['g', 'hl', 'filter', 'gap', 'k'], columns='fold', values=['net', 'n', 'win'])
        piv = piv.dropna()
        sel = pd.DataFrame({'sel_min': piv['net'][[0, 1]].min(axis=1), 'sel_mean': piv['net'][[0, 1]].mean(axis=1), 'confirm': piv['net'][2],
                            'n_min': piv['n'].min(axis=1), 'win': piv['win'].mean(axis=1)})
        sel = sel[sel['n_min'] >= 100]
        sel = sel.sort_values(['sel_min', 'sel_mean'], ascending=False)
        best_key = sel.index[0]
        cur_key = (f'cur_{hz}', cur['hl'] or 0, cur['filter'], cur['gap'] if cur['gap'] is not None else -1, cur['k'])
        cur_row = sel.loc[cur_key] if cur_key in sel.index else None
        b = sel.loc[best_key]
        switch = bool(b['confirm'] > 0 and (cur_row is None or b['confirm'] > cur_row['confirm'] + 0.02))
        chosen_key = best_key if switch else (cur_key if cur_row is not None else best_key)
        g, hl, flt, gap, k = chosen_key
        gg = cand_g[g]
        new = {'H': gg['H'], 'tm': gg['tm'], 'sm': gg['sm'], 'trm': gg['trm'], 'k': int(k), 'filter': flt, 'hl': int(hl) or None, 'gap': None if gap == -1 else float(gap)}
        rules[hz] = new
        lk = (g, hl or None, flt, None if gap == -1 else gap, k)
        tops = pd.concat(keep.get(lk, [])) if lk in keep else None
        ch = sel.loc[chosen_key]
        report[hz] = {'switched': switch, 'rule': new,
                      'chosen': {'sel_min': round(float(ch['sel_min']), 2), 'confirm': round(float(ch['confirm']), 2), 'win': round(float(ch['win']), 1)},
                      'current_before': None if cur_row is None else {'sel_min': round(float(cur_row['sel_min']), 2), 'confirm': round(float(cur_row['confirm']), 2)},
                      'tested': int(len(sel)), 'top5': [{'rule': dict(zip(['g', 'hl', 'filter', 'gap', 'k'], [str(x) for x in i])), 'sel_min': round(float(r_['sel_min']), 2), 'confirm': round(float(r_['confirm']), 2)} for i, r_ in sel.head(5).iterrows()],
                      'lessons': lessons(tops, 'ret', cost) if tops is not None and len(tops) else None}
        scan.log(f'learn {hz}: {"SWITCH to" if switch else "keep"} {new} (choose-years worst {ch["sel_min"]:.2f}%, confirm year {ch["confirm"]:.2f}%)')
    hist = old.get('history', [])[-20:] + [{'date': scan.NOW.date().isoformat(), **{hz: {'switched': report[hz]['switched'], 'confirm': report[hz]['chosen']['confirm']} for hz in report}}]
    json.dump({'generated': scan.NOW.isoformat(timespec='minutes'), 'rules': rules, 'report': report, 'history': hist}, open(OUT, 'w'), indent=1, default=float)
    scan.log(f'learn done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
