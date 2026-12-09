#!/usr/bin/env python3
"""Weekly self-learning: champion vs challengers.

For each holding period (day = intraday open→close, week, month) on 3 separate yearly test windows
(each model only ever sees data from before its window):
  1. RULES   - many entry/exit rules: target/stop sizes, trailing stops, time exits, market-health filter,
               'skip if it opens too high', picks per day, weighting recent data more.
  2. BRAINS  - several algorithms on the chosen rule: gradient boosting, LightGBM ranker, random forest,
               a linear rank model, and a blend of all four.
  3. LESSONS - conditions where the picks lost money in every test year become automatic 'avoid' filters.
To avoid fooling itself, everything is CHOSEN on the two older windows and CONFIRMED on the newest one.
A challenger replaces the champion only if it also wins on that confirmation year. Writes data/config.json.
"""
import json, os, sys, time, itertools
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan, model as M

OUT = os.path.join(scan.DATA, 'config.json')
G = lambda H, tm, sm, trm=None: {'H': H, 'tm': tm, 'sm': sm, 'trm': trm}
GEOMS = {
    'day': {'d1': G(1, 1.0, 1.0), 'd2': G(1, 0.8, 0.6), 'd3': G(1, 1.5, 1.2), 'd4': G(1, None, 1.2), 'd5': G(1, 1.2, 0.8)},
    'week': {'w1': G(5, None, 1.8), 'w2': G(5, 2.5, 1.5), 'w3': G(5, None, 1.5, 2.0), 'w4': G(5, None, 2.0, 2.5), 'w5': G(5, 3.5, 1.5)},
    'month': {'m1': G(21, None, 3.0), 'm2': G(21, None, 3.0, 3.0), 'm3': G(21, None, 2.5, 4.0), 'm4': G(21, 5.0, 2.5), 'm5': G(21, None, 4.0, 2.5)},
}
GAPS = {'day': [None, 1.0, 2.0], 'week': [None, 2.0, 4.0], 'month': [None, 3.0, 6.0]}
KS = {'day': [3, 5, 10], 'week': [5, 10], 'month': [5, 10]}
FILTERS = ['all', 'breadth50']
HLS = [None, 365]
FOLD = 250
MIN_TRADES = 100
EVAL_COLS = ['date', 's', 'breadth', 'gapn', 'rsi', 'atrp', 'mkt_up', 'r21', 'r5', 'vr1', 'c_s200', 'vix', 'st_dir', 'adx']


def fold_bounds(ld):
    out = []
    for fi in range(3):
        f = 3 - fi
        start = ld[-f * FOLD]
        end = ld[-(f - 1) * FOLD] if f > 1 else ld[-1] + np.timedelta64(1, 'D')
        out.append((start, end))
    return out


def evaluate(P, idxs, scores, col, hz, cfg, cost):
    """Per-fold mean net % of the daily top-k under rule cfg. idxs/scores: list per fold."""
    nets, wins, ns = [], [], []
    for ix, sc in zip(idxs, scores):
        te = P.loc[ix, EVAL_COLS + [col]].assign(pr=sc)
        te = te[M.tradable(te, hz, cfg)]
        top = te.sort_values('pr', ascending=False).groupby('date').head(cfg['k'])
        net = top[col] - cost
        nets.append(float(net.mean()) if len(net) else -9.0)
        wins.append(float((net > 0).mean() * 100) if len(net) else 0.0)
        ns.append(int(len(top)))
    return nets, wins, ns


def score_row(nets, ns):
    return {'sel_min': min(nets[:2]), 'sel_mean': float(np.mean(nets[:2])), 'confirm': nets[2], 'n_min': min(ns)}


def lessons(P, idxs, scores, col, hz, cfg, cost):
    parts = []
    for ix, sc in zip(idxs, scores):
        te = P.loc[ix, EVAL_COLS + [col]].assign(pr=sc)
        te = te[M.tradable(te, hz, cfg)]
        parts.append(te.sort_values('pr', ascending=False).groupby('date').head(cfg['k']))
    t = pd.concat(parts)
    t = t.assign(net=t[col] - cost)
    base = float(t['net'].mean())
    out = []
    for k, (label, fn) in M.AVOID.items():
        m = np.asarray(fn(t), bool)
        if m.sum() >= 60:
            out.append({'k': k, 'when': label, 'n': int(m.sum()), 'avg': round(float(t.loc[m, 'net'].mean()), 2), 'win': round(float((t.loc[m, 'net'] > 0).mean() * 100), 1)})
    out.sort(key=lambda x: x['avg'])
    return {'base': round(base, 2), 'worst': [x for x in out if x['avg'] < base][:4], 'best': [x for x in out[::-1] if x['avg'] > base][:3]}


def main():
    t0 = time.time()
    uni = scan.get_universe()
    prices = scan.download_prices([u['s'] for u in uni], period='5y')
    nifty = scan.yseries('^NSEI', '5y')
    vix = scan.yseries('^INDIAVIX', '5y')
    secs = {u['s']: u['sec'] for u in uni}
    cur_cfg = M.CFG
    allg = {name: g for hz in GEOMS for name, g in GEOMS[hz].items()}
    allg.update({f'cur_{hz}': {x: cur_cfg[hz][x] for x in ('H', 'tm', 'sm', 'trm')} for hz in GEOMS})
    P = M.build_panel(prices, secs, nifty, scan.log, geoms=allg, vix=vix)
    del prices
    scan.log(f'learn: panel ready ({time.time() - t0:.0f}s)')
    try:
        old = json.load(open(OUT))
    except Exception:
        old = {}
    rules, report = dict(old.get('rules', {})), {}
    for hz in GEOMS:
        cost, cur = M.COST[hz], cur_cfg[hz]
        cand_g = dict(GEOMS[hz]); cand_g[f'cur_{hz}'] = allg[f'cur_{hz}']
        # ---------- 1. RULES (gradient boosting as the common yardstick)
        rows, cache = [], {}
        for gname, g in cand_g.items():
            col = f'ret_{gname}'
            lab = P[P[col].notna()]
            ld = np.sort(lab['date'].unique())
            for hl in HLS:
                idxs, scs = [], []
                for start, end in fold_bounds(ld):
                    tr = lab[lab['date'] < start - np.timedelta64(int(g['H'] * 1.6) + 2, 'D')]
                    te = lab[(lab['date'] >= start) & (lab['date'] < end)]
                    idxs.append(te.index.values)
                    scs.append(M.fit_predict('hgb', tr, te, col, hl))
                cache[(gname, hl)] = (idxs, scs)
                for flt, gap, k in itertools.product(FILTERS, GAPS[hz], KS[hz]):
                    c = {'filter': flt, 'gap': gap, 'k': k, 'avoid': []}
                    nets, wins, ns = evaluate(P, idxs, scs, col, hz, c, cost)
                    rows.append({'g': gname, 'hl': hl, 'filter': flt, 'gap': gap, 'k': k, **score_row(nets, ns), 'win': float(np.mean(wins))})
                scan.log(f'learn {hz} rules {gname} hl={hl} ({time.time() - t0:.0f}s)')
        R = pd.DataFrame(rows)
        R = R[R['n_min'] >= MIN_TRADES].sort_values(['sel_min', 'sel_mean'], ascending=False)
        isc = lambda r: r['g'] == f'cur_{hz}' and r['hl'] == cur['hl'] and r['filter'] == cur['filter'] and (r['gap'] == cur['gap'] or (pd.isna(r['gap']) and cur['gap'] is None)) and r['k'] == cur['k']
        cur_rows = R[R.apply(isc, axis=1)]
        cur_r = cur_rows.iloc[0] if len(cur_rows) else None
        best = R.iloc[0]
        sw_rule = bool(best['confirm'] > 0 and best['sel_min'] > 0 and (cur_r is None or best['confirm'] > cur_r['confirm'] + 0.02))
        ch = best if sw_rule or cur_r is None else cur_r
        gname, hl = ch['g'], (None if pd.isna(ch['hl']) else ch['hl'])
        gap = None if pd.isna(ch['gap']) else float(ch['gap'])
        gg = cand_g[gname]
        rule = {'H': gg['H'], 'tm': gg['tm'], 'sm': gg['sm'], 'trm': gg['trm'], 'k': int(ch['k']), 'filter': ch['filter'], 'hl': int(hl) if hl else None, 'gap': gap}
        col = f'ret_{gname}'
        lab = P[P[col].notna()]
        ld = np.sort(lab['date'].unique())
        idxs, hgb_sc = cache[(gname, hl)]
        ev_cfg = dict(rule, avoid=[])
        # ---------- 2. BRAINS
        scores = {'hgb': hgb_sc}
        for algo in ('lgb_rank', 'rf', 'ridge'):
            try:
                sc = []
                for (start, end), ix in zip(fold_bounds(ld), idxs):
                    tr = lab[lab['date'] < start - np.timedelta64(int(gg['H'] * 1.6) + 2, 'D')]
                    sc.append(M.fit_predict(algo, tr, P.loc[ix], col, rule['hl']))
                scores[algo] = sc
            except Exception as e:
                scan.log('WARN learn algo', algo, e)
            scan.log(f'learn {hz} brain {algo} ({time.time() - t0:.0f}s)')
        if all(a in scores for a in ('hgb', 'lgb_rank', 'rf', 'ridge')):
            scores['blend'] = [np.mean([M.day_rank(P.loc[ix, ['date']], scores[a][f]) for a in ('hgb', 'lgb_rank', 'rf', 'ridge')], axis=0) for f, ix in enumerate(idxs)]
        brains = {}
        for a, sc in scores.items():
            nets, wins, ns = evaluate(P, idxs, sc, col, hz, ev_cfg, cost)
            brains[a] = {**score_row(nets, ns), 'nets': [round(x, 2) for x in nets], 'win': round(float(np.mean(wins)), 1)}
        cur_algo = cur.get('algo') or 'hgb'
        if cur_algo not in brains:
            cur_algo = 'hgb'
        best_a = max(brains, key=lambda a: (brains[a]['sel_min'], brains[a]['sel_mean']))
        sw_algo = bool(best_a != cur_algo and brains[best_a]['confirm'] > 0 and brains[best_a]['sel_min'] > 0 and brains[best_a]['confirm'] > brains[cur_algo]['confirm'] + 0.02)
        algo = best_a if sw_algo else cur_algo
        rule['algo'] = algo
        # ---------- 3. LESSONS -> avoid filters (greedy, must help on the choose-years AND the confirm year)
        sc = scores[algo]
        avoid = []
        base_n, _, base_ns = evaluate(P, idxs, sc, col, hz, dict(rule, avoid=[]), cost)
        base = score_row(base_n, base_ns)
        tried = []
        for _ in range(3):
            best_c, best_s = None, base
            for a in M.AVOID:
                if a in avoid or (a == 'gap_up2' and rule['gap'] is not None and rule['gap'] <= 2):
                    continue
                n2, _, ns2 = evaluate(P, idxs, sc, col, hz, dict(rule, avoid=avoid + [a]), cost)
                s2 = score_row(n2, ns2)
                tried.append({'k': a, 'sel_min': round(s2['sel_min'], 2), 'confirm': round(s2['confirm'], 2)})
                if s2['n_min'] >= MIN_TRADES and s2['sel_min'] > best_s['sel_min'] + 0.03 and s2['confirm'] >= base['confirm']:
                    best_c, best_s = a, s2
            if not best_c:
                break
            avoid.append(best_c)
            base = best_s
        rule['avoid'] = avoid
        rules[hz] = rule
        final_n, final_w, final_ns = evaluate(P, idxs, sc, col, hz, rule, cost)
        imp = M.importance(lab[lab['date'] < fold_bounds(ld)[2][0]], col, rule['hl'])
        report[hz] = {'switched': sw_rule or sw_algo or bool(avoid and avoid != (cur.get('avoid') or [])), 'rule_switched': sw_rule, 'algo_switched': sw_algo, 'rule': rule,
                      'chosen': {'sel_min': round(min(final_n[:2]), 2), 'confirm': round(final_n[2], 2), 'win': round(float(np.mean(final_w)), 1), 'nets': [round(x, 2) for x in final_n]},
                      'current_before': None if cur_r is None else {'sel_min': round(float(cur_r['sel_min']), 2), 'confirm': round(float(cur_r['confirm']), 2), 'algo': cur.get('algo') or 'hgb'},
                      'brains': {a: {**v, 'label': M.ALGO_LABEL.get(a, a)} for a, v in brains.items()},
                      'avoid': [{'k': a, 't': M.AVOID[a][0]} for a in avoid],
                      'tested': int(len(R)) + len(brains) + len(tried), 'top_features': imp,
                      'lessons': lessons(P, idxs, sc, col, hz, rule, cost)}
        scan.log(f'learn {hz}: rule {"NEW" if sw_rule else "kept"} {rule} | brain {algo} {"NEW" if sw_algo else "kept"} | avoid {avoid} | nets {final_n}')
    hist = old.get('history', [])[-30:] + [{'date': scan.NOW.date().isoformat(), **{hz: {'switched': report[hz]['switched'], 'confirm': report[hz]['chosen']['confirm'], 'algo': report[hz]['rule']['algo']} for hz in report}}]
    json.dump({'generated': scan.NOW.isoformat(timespec='minutes'), 'rules': rules, 'report': report, 'history': hist}, open(OUT, 'w'), indent=1, default=float)
    scan.log(f'learn done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
