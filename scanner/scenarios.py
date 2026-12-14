"""What-if scenarios for rate decisions: how markets and stocks moved after past hikes / holds / cuts,
plus prediction-market odds for the next decision where a free source exists.

Fed outcomes come from FRED (upper bound of the fed funds target, DFEDTARU), so they label themselves.
RBI outcomes are a checked table (RBI press releases / news), extended by hand after each meeting.
"""
import io, json, math, datetime as dt
import numpy as np
import pandas as pd

OUTCOMES = ['hike', 'hold', 'cut']

# Fed decisions by US decision date (checked against FRED DFEDTARU). FRED often times out from GitHub's servers,
# so this table is the base and FRED only adds newer meetings.
FED_OUTCOMES = {
    '2023-02-01': 'hike', '2023-03-22': 'hike', '2023-05-03': 'hike', '2023-06-14': 'hold', '2023-07-26': 'hike', '2023-09-20': 'hold',
    '2023-11-01': 'hold', '2023-12-13': 'hold', '2024-01-31': 'hold', '2024-03-20': 'hold', '2024-05-01': 'hold', '2024-06-12': 'hold',
    '2024-07-31': 'hold', '2024-09-18': 'cut', '2024-11-07': 'cut', '2024-12-18': 'cut', '2025-01-29': 'hold', '2025-03-19': 'hold',
    '2025-05-07': 'hold', '2025-06-18': 'hold', '2025-07-30': 'hold', '2025-09-17': 'cut', '2025-10-29': 'cut', '2025-12-10': 'cut',
    '2026-01-28': 'hold', '2026-03-18': 'hold', '2026-04-29': 'hold', '2026-06-17': 'hold', '2026-07-29': 'hold', '2026-09-16': 'hike',
    '2026-10-28': 'hold', '2026-12-09': 'hike',
}

# RBI repo-rate decisions on the policy day (verified against RBI releases and news coverage).
RBI_OUTCOMES = {
    '2023-02-08': 'hike', '2023-04-06': 'hold', '2023-06-08': 'hold', '2023-08-10': 'hold', '2023-10-06': 'hold', '2023-12-08': 'hold',
    '2024-02-08': 'hold', '2024-04-05': 'hold', '2024-06-07': 'hold', '2024-08-08': 'hold', '2024-10-09': 'hold', '2024-12-06': 'hold',
    '2025-02-07': 'cut', '2025-04-09': 'cut', '2025-06-06': 'cut', '2025-08-06': 'hold', '2025-10-01': 'hold', '2025-12-05': 'cut',
    '2026-02-06': 'hold', '2026-04-08': 'hold', '2026-06-05': 'hold', '2026-08-05': 'hold', '2026-10-07': 'hike', '2026-12-04': 'hike',
}


def fomc_us_date(d, from_static):
    """The static calendar stores Fed decisions on the IST date (after midnight); history uses the US date."""
    return (dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat() if from_static else d


def fed_outcomes(dates, http, log):
    try:
        r = http('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU', timeout=20)
        s = pd.read_csv(io.StringIO(r.text))
        s.columns = ['d', 'v']
        s['d'] = pd.to_datetime(s['d'])
        s['v'] = pd.to_numeric(s['v'], errors='coerce')
        s = s.dropna().set_index('d')['v'].sort_index()
    except Exception as e:
        log(f'scenarios: FRED failed ({e})')
        return {}
    out = {}
    for d in dates:
        t = pd.Timestamp(d)
        before = s[:t - pd.Timedelta(days=1)]
        after = s[t + pd.Timedelta(days=1):]
        if before.empty or after.empty:
            continue
        ch = after.iloc[0] - before.iloc[-1]
        out[d] = 'hike' if ch > 0.01 else 'cut' if ch < -0.01 else 'hold'
    return out


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fed_odds(next_date_ist, http, log):
    """Polymarket 'Fed decision in <Month>?' market for the next meeting → {'hike','hold','cut'} in %."""
    if not next_date_ist:
        return None
    nd = dt.date.fromisoformat(next_date_ist)
    month = nd.strftime('%B')
    try:
        r = http(f'https://gamma-api.polymarket.com/public-search?q=fed%20decision%20in%20{month}&limit_per_type=20', timeout=30)
        evs = r.json().get('events') or []
    except Exception as e:
        log(f'scenarios: Polymarket failed ({e})')
        return None
    for ev in evs:
        title = (ev.get('title') or '').lower()
        if not title.startswith('fed decision in') or ev.get('closed'):
            continue
        try:
            end = dt.date.fromisoformat((ev.get('endDate') or '')[:10])
        except ValueError:
            continue
        if abs((end - nd).days) > 4:
            continue
        b = {k: 0.0 for k in OUTCOMES}
        for m in ev.get('markets') or []:
            if m.get('closed'):
                continue
            g = (m.get('groupItemTitle') or m.get('question') or '').lower()
            pr = m.get('outcomePrices')
            if isinstance(pr, str):
                try:
                    pr = json.loads(pr)
                except Exception:
                    pr = None
            p = _num(pr[0]) if pr else None
            if p is None:
                continue
            k = 'hike' if 'increase' in g or 'hike' in g else 'cut' if 'decrease' in g or 'cut' in g else 'hold' if 'no change' in g else None
            if k:
                b[k] += p
        tot = sum(b.values())
        if tot < 0.5:
            continue
        return {'p': {k: round(v / tot * 100) for k, v in b.items()}, 'src': 'Polymarket', 'title': ev.get('title'),
                'url': 'https://polymarket.com/event/' + (ev.get('slug') or ''), 'for': next_date_ist,
                'vol': round(_num(ev.get('volume')) or 0)}
    log(f'scenarios: no open Polymarket market for {month}')
    return None


def _st(a):
    a = np.array([x for x in a if x is not None and math.isfinite(x)]) * 100
    if not len(a):
        return None
    return {'avg': round(float(a.mean()), 2), 'win': round(float((a > 0).mean() * 100)), 'n': int(len(a)),
            'worst': round(float(a.min()), 2), 'best': round(float(a.max()), 2)}


def _rets(df, dates, lag, h, idx):
    """{date: return} buying the close before the reaction session and selling h sessions later."""
    if df is None or len(df) < 60:
        return {}
    ix, c = idx(df), df['Close'].values.astype(float)
    out = {}
    for d in dates:
        r = int(ix.searchsorted(pd.Timestamp(d), side='right' if lag else 'left'))
        if 1 <= r and r + h - 1 < len(c) and c[r - 1] > 0:
            out[d] = c[r + h - 1] / c[r - 1] - 1
    return out


def build(et, lag, labels, series, prices, stocks, idx, odds=None, top=8):
    """labels: {date: outcome}. Returns per-outcome market moves and stock lists."""
    by = {o: sorted(d for d, v in labels.items() if v == o) for o in OUTCOMES}
    by = {o: v for o, v in by.items() if v}
    if not by:
        return None
    inst = {o: {} for o in by}
    for name, df in series.items():
        if et != 'fomc' and name in ('Bitcoin', 'Ethereum'):
            continue
        for o, ds in by.items():
            r1, r3 = _rets(df, ds, lag, 1, idx), _rets(df, ds, lag, 3, idx)
            s1, s3 = _st(list(r1.values())), _st(list(r3.values()))
            if s1:
                inst[o][name] = {'1': s1, '3': s3}
    liquid = [x for x in stocks if (x.get('tv') or 0) >= 2 and (x.get('px') or 0) >= 10 and x['s'] in prices]
    alld = sorted(labels)
    st = {o: {'1': {'up': [], 'down': []}, '3': {'up': [], 'down': []}} for o in by}
    for h in (1, 3):
        rows = {o: [] for o in by}
        for x in liquid:
            rs = _rets(prices[x['s']], alld, lag, h, idx)
            if not rs:
                continue
            for o, ds in by.items():
                a = [rs[d] for d in ds if d in rs]
                need = max(min(3, len(ds)), int(0.6 * len(ds)))  # skip new listings that missed most past events
                if len(a) < need:
                    continue
                s = _st(a)
                med = float(np.median(np.array(a) * 100))
                rows[o].append({'s': x['s'], 'n': x['n'], 'sec': x.get('sec'), 'px': x['px'], 'atrp': x.get('atrp'),
                                'avg': s['avg'], 'win': s['win'], 'cnt': s['n'], 'worst': s['worst'], 'best': s['best'],
                                'sc': s['avg'] * 0.5 + med * 0.5 + (s['win'] - 50) * 0.03})
        for o, R in rows.items():
            up = sorted([r for r in R if r['avg'] > 0 and r['win'] >= 60], key=lambda r: -r['sc'])[:top]
            dn = sorted([r for r in R if r['avg'] < 0 and r['win'] <= 40], key=lambda r: r['sc'])[:6]
            for r in up + dn:
                r.pop('sc', None)
            st[o][str(h)] = {'up': up, 'down': dn}
    last = sorted(labels.items())[-6:]
    return {'n': {o: len(v) for o, v in by.items()}, 'inst': inst, 'stocks': st, 'odds': odds,
            'last': [{'d': d, 'o': o} for d, o in last]}


def build_all(prices, stocks, series, events_static, EVENT_HIST, http, now, log, idx):
    import time
    t0 = time.time()
    today = now.date().isoformat()
    out = {}
    # --- Fed
    cfg = EVENT_HIST['fomc']
    static_past = [fomc_us_date(e['date'], True) for e in events_static if e.get('type') == 'fomc' and e['date'] <= today]
    dates = sorted(set(cfg['dates']) | set(static_past))
    labels = {d: o for d, o in FED_OUTCOMES.items() if d < today}
    newer = [d for d in dates if d not in labels]
    if newer and http:
        labels.update(fed_outcomes(newer, http, log))
    nxt = min((e['date'] for e in events_static if e.get('type') == 'fomc' and e['date'] > today), default=None)
    odds = fed_odds(nxt, http, log) if http else None
    if labels:
        out['fomc'] = build('fomc', cfg['lag'], labels, series, prices, stocks, idx, odds)
    # --- RBI
    cfg = EVENT_HIST['rbi']
    labels = {d: o for d, o in RBI_OUTCOMES.items() if d <= today}
    r = build('rbi', cfg['lag'], labels, series, prices, stocks, idx, None)
    if r:
        out['rbi'] = r
    out = {k: v for k, v in out.items() if v}
    log(f'scenarios: {[(k, v["n"], bool(v["odds"])) for k, v in out.items()]} ({time.time() - t0:.0f}s)')
    return out
