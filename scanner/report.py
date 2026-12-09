"""Daily prediction report: what the app picked, what happened, why trades failed, and what to improve.
Built every evening from data/log.json (already scored against real NSE prices). Writes data/report.json."""
import json, os
import numpy as np
import pandas as pd

GROUPS = [('trader', 'day', '⚡ Intraday'), ('trader', 'week', '📦 Week'), ('trader', 'month', '📦 Month'), ('trader50', 'day', 'Nifty 50 intraday'),
          ('trader50', 'week', 'Nifty 50 week'), ('trader50', 'month', 'Nifty 50 month'), ('event', 'event1', '📅 Event 1-day'), ('event', 'event3', '📅 Event 3-day'),
          ('invest', '1W', '🌱 Invest 1W'), ('invest', '1M', '🌱 Invest 1M'), ('invest', '3M', '🌱 Invest 3M')]
COST = {'day': 0.10, 'week': 0.25, 'month': 0.25, 'event1': 0.25, 'event3': 0.25, '1W': 0.25, '1M': 0.25, '3M': 0.25}
REASON_TXT = {
    'gap_dn': 'Opened below the stop (overnight news / gap down)',
    'market': 'The whole market fell',
    'sector': 'Its sector fell',
    'whipsaw': 'Stop hit, then the price recovered (stop too tight)',
    'faded_gap': 'Opened higher, then faded',
    'stock': 'Stock-specific weakness',
    'target': 'Hit the target', 'trail': 'Trailing stop locked a profit', 'time': 'Held to the time exit',
}


def _bars(df, after):
    d = df.copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[d.index > pd.Timestamp(after)]


def classify(r, prices, secs, sec_moves):
    net = r['ret'] - COST.get(r['hz'], 0.25)
    if net > 0:
        if r['st'] == 'win' and r.get('TR') and r['T'] >= 900:
            return 'trail'
        return 'target' if r['st'] == 'win' else 'time'
    if r['st'] == 'loss' and r['S'] < 900 and r['ret'] < -r['S'] - 0.3:
        return 'gap_dn'
    if r.get('ref') and r.get('entry') and (r['entry'] / r['ref'] - 1) * 100 > 1.0:
        return 'faded_gap'
    if (r.get('nifty') or 0) < -0.5:
        return 'market'
    sm = sec_moves.get((secs.get(r['s']), r.get('ed'), r.get('xd')))
    if sm is not None and sm < -1.0:
        return 'sector'
    if r['st'] == 'loss':
        df = prices.get(r['s'])
        if df is not None:
            b = _bars(df, r['d'])
            H = r.get('H') or {'day': 1, 'week': 5, 'month': 21}.get(r['hz'], 5)
            if len(b) >= H and r.get('entry') and b['Close'].values[H - 1] > r['entry']:
                return 'whipsaw'
    return 'stock'


def sector_move(prices, secs, sec, ed, xd, cache):
    key = (sec, ed, xd)
    if key in cache or not sec or not ed or not xd:
        return cache.get(key)
    rs = []
    for s, sc in secs.items():
        if sc != sec or s not in prices:
            continue
        d = prices[s]
        try:
            idx = pd.to_datetime(d.index).tz_localize(None).normalize()
            o = d['Open'].values[idx.get_loc(pd.Timestamp(ed))]
            c = d['Close'].values[idx.get_loc(pd.Timestamp(xd))]
            rs.append((c / o - 1) * 100)
        except Exception:
            continue
        if len(rs) >= 40:
            break
    cache[key] = float(np.median(rs)) if len(rs) >= 5 else None
    return cache[key]


def stats(rs, hz):
    if not rs:
        return None
    c = COST.get(hz, 0.25)
    nets = [r['ret'] - c for r in rs]
    return {'n': len(nets), 'win': round(sum(x > 0 for x in nets) / len(nets) * 100, 1), 'avg': round(float(np.mean(nets)), 2), 'sum': round(float(np.sum(nets)), 2),
            'best': round(max(nets), 2), 'worst': round(min(nets), 2)}


def build(L, prices, secs, nifty, asof, oos, cfg, out_path, log):
    try:
        old = json.load(open(out_path))
    except Exception:
        old = {}
    recs = [r for r in L['records'] if r['st'] in ('win', 'loss', 'exit')]
    cache = {}
    for r in recs:
        if 'why' not in r:
            sm = sector_move(prices, secs, secs.get(r['s']), r.get('ed'), r.get('xd'), cache)
            r['why'] = classify(r, prices, secs, {(secs.get(r['s']), r.get('ed'), r.get('xd')): sm})
    # sessions with closed trades (most recent first)
    days = sorted({r['xd'] for r in recs if r.get('xd')}, reverse=True)
    day = days[0] if days else asof
    def grp(rs, src, hz, buy=None):
        x = [r for r in rs if r['src'] == src and r['hz'] == hz]
        if buy is not None:
            x = [r for r in x if bool(r.get('act') or r.get('note') == 'buy') == buy]
        return x
    today = [r for r in recs if r.get('xd') == day]
    per = []
    for src, hz, label in GROUPS:
        a = grp(today, src, hz)
        if a:
            per.append({'src': src, 'hz': hz, 'label': label, 'all': stats(a, hz), 'buy': stats(grp(today, src, hz, True), hz)})
    trades = sorted([{'s': r['s'], 'n': r.get('n', r['s']), 'src': r['src'], 'hz': r['hz'], 'buy': bool(r.get('act') or r.get('note') == 'buy'), 'd': r['d'], 'ed': r.get('ed'),
                      'entry': r.get('entry'), 'ret': r['ret'], 'net': round(r['ret'] - COST.get(r['hz'], 0.25), 2), 'st': r['st'], 'why': r['why'],
                      'why_t': REASON_TXT.get(r['why'], r['why']), 'nifty': r.get('nifty')} for r in today], key=lambda t: -t['net'])
    # rolling windows by session count
    def window(n):
        ds = set(days[:n])
        return [r for r in recs if r.get('xd') in ds]
    roll = {}
    for src, hz, label in GROUPS[:6]:
        roll[f'{src}|{hz}'] = {'label': label, **{f'd{n}': {'all': stats(grp(window(n), src, hz), hz), 'buy': stats(grp(window(n), src, hz, True), hz)} for n in (5, 20, 60)}}
    # why we lost (last 20 sessions, app's trader picks)
    w20 = [r for r in window(20) if r['src'] in ('trader', 'trader50')]
    losses = [r for r in w20 if r['ret'] - COST.get(r['hz'], 0.25) <= 0]
    rc = pd.Series([r['why'] for r in losses]).value_counts().to_dict() if losses else {}
    reasons = [{'k': k, 't': REASON_TXT.get(k, k), 'n': int(v), 'pct': round(v / len(losses) * 100)} for k, v in rc.items()]
    improve = []
    share = lambda k: rc.get(k, 0) / max(1, len(losses))
    if len(losses) >= 8:
        if share('whipsaw') >= 0.35:
            improve.append('Many stops were hit and then the price recovered, so stops look too tight. This week’s self-test will try wider and trailing stops.')
        if share('market') >= 0.35:
            improve.append('Most losses came from market-wide falls. The market filters (Nifty trend, breadth, VIX) are being re-tested so the app sits out more of those days.')
        if share('faded_gap') >= 0.25:
            improve.append('Picks that opened higher than the signal price often faded. The “skip if it opens too high” rule is being re-tested.')
        if share('gap_dn') >= 0.25:
            improve.append('Overnight gap-downs caused large losses. Holding overnight is risky right now, so prefer intraday or smaller size.')
        if share('sector') >= 0.3:
            improve.append('Whole sectors fell together. The app limits picks per sector; spread your buys across sectors.')
        if share('stock') >= 0.5:
            improve.append('Most losses were stock-specific (news, results). Check the event radar for result dates before buying.')
    for hz in ('day', 'week', 'month'):
        b = (roll.get(f'trader|{hz}') or {}).get('d20', {}).get('buy')
        o = (oos or {}).get(hz) or {}
        if b and b['n'] >= 15 and o.get('net') is not None and b['avg'] < o['net'] - 0.5:
            improve.append(f'{ {"day": "Intraday", "week": "Week", "month": "Month"}[hz] } buy signals are earning {b["avg"]}% per trade live vs {o["net"]}% in testing. The live guard will pause them if this continues.')
    if not improve:
        improve.append('No repeating failure pattern yet. More finished trades are needed before drawing conclusions.' if len(losses) < 8 else 'Losses are spread across reasons with no single pattern. Keep following the rules and position sizes.')
    learned = []
    rep = (cfg or {}).get('report') or {}
    for hz, r in rep.items():
        if r.get('switched'):
            bits = []
            if r.get('rule_switched'):
                bits.append('a new entry/exit rule')
            if r.get('algo_switched'):
                bits.append(f'a new brain ({r["brains"][r["rule"]["algo"]]["label"]})')
            if r.get('avoid'):
                bits.append('avoid ' + ', '.join(a['t'] for a in r['avoid']))
            learned.append(f'{ {"day": "Intraday", "week": "Week", "month": "Month"}.get(hz, hz) }: ' + (', '.join(bits) or 'updated') + f' (newest test year {r["chosen"]["confirm"]:+.2f}%/trade).')
    # equity curve of the app's picks (sum of net % per session) vs Nifty
    curve = []
    ns = None
    if nifty is not None:
        ns = nifty['Close'].copy()
        ns.index = pd.to_datetime(ns.index).tz_localize(None).normalize()
    cum_b = cum_a = 0.0
    for d in sorted(days[:60]):
        a = [r for r in recs if r.get('xd') == d and r['src'] == 'trader']
        b = [r for r in a if r.get('act') or r.get('note') == 'buy']
        cum_a += float(np.mean([r['ret'] - COST.get(r['hz'], .25) for r in a])) if a else 0
        cum_b += float(np.mean([r['ret'] - COST.get(r['hz'], .25) for r in b])) if b else 0
        nv = None
        if ns is not None:
            try:
                nv = round(float(ns.loc[:pd.Timestamp(d)].iloc[-1] / ns.loc[:pd.Timestamp(sorted(days[:60])[0])].iloc[-1] * 100 - 100), 2)
            except Exception:
                pass
        curve.append({'d': d, 'all': round(cum_a, 2), 'buy': round(cum_b, 2), 'nifty': nv})
    hist = [h for h in old.get('history', []) if h.get('d') != day][-89:]
    tb = [t for t in trades if t['src'] == 'trader']
    hist.append({'d': day, 'n': len(tb), 'win': round(sum(t['net'] > 0 for t in tb) / len(tb) * 100) if tb else None, 'avg': round(float(np.mean([t['net'] for t in tb])), 2) if tb else None,
                 'buy_n': sum(t['buy'] for t in tb), 'buy_avg': round(float(np.mean([t['net'] for t in tb if t['buy']])), 2) if any(t['buy'] for t in tb) else None})
    out = {'date': day, 'asof': asof, 'per': per, 'trades': trades[:60], 'roll': roll, 'reasons': reasons, 'improve': improve, 'learned': learned,
           'curve': curve, 'history': hist, 'open': sum(r['st'] in ('open', 'pending') for r in L['records'])}
    json.dump(out, open(out_path, 'w'), default=float)
    log(f'report: {day} {len(trades)} trades closed, {len(losses)} losses in 20 sessions')
    return out
