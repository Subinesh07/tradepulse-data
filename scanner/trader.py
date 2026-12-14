"""Event Trader: short swing setups (1–10 days) for index ETFs, volatile stocks and results plays,
plus event studies (how markets moved around past RBI / Fed / GDP / Budget days)."""
import math, time, datetime as dt
import numpy as np
import pandas as pd

# Past event dates. RBI (rbi.org.in), FOMC (federalreserve.gov, US date), GDP (MoSPI, ~4 PM IST release), Union Budget.
# lag 0 = markets react the same session; lag 1 = first session after the date (announcement after Indian close).
EVENT_HIST = {
    'rbi': {'label': 'RBI policy day', 'lag': 0, 'dates': [
        '2023-02-08', '2023-04-06', '2023-06-08', '2023-08-10', '2023-10-06', '2023-12-08', '2024-02-08', '2024-04-05', '2024-06-07', '2024-08-08',
        '2024-10-09', '2024-12-06', '2025-02-07', '2025-04-09', '2025-06-06', '2025-08-06', '2025-10-01', '2025-12-05', '2026-02-06', '2026-04-08',
        '2026-06-05', '2026-08-05', '2026-10-07']},
    'fomc': {'label': 'US Fed decision', 'lag': 1, 'dates': [
        '2023-02-01', '2023-03-22', '2023-05-03', '2023-06-14', '2023-07-26', '2023-09-20', '2023-11-01', '2023-12-13', '2024-01-31', '2024-03-20',
        '2024-05-01', '2024-06-12', '2024-07-31', '2024-09-18', '2024-11-07', '2024-12-18', '2025-01-29', '2025-03-19', '2025-05-07', '2025-06-18',
        '2025-07-30', '2025-09-17', '2025-10-29', '2025-12-10', '2026-01-28', '2026-03-18', '2026-04-29', '2026-06-17', '2026-07-29', '2026-09-16', '2026-10-28']},
    'india_gdp': {'label': 'India GDP release', 'lag': 1, 'dates': [
        '2023-02-28', '2023-05-31', '2023-08-31', '2023-11-30', '2024-02-29', '2024-05-31', '2024-08-30', '2024-11-29', '2025-02-28', '2025-05-30',
        '2025-08-29', '2025-11-28', '2026-02-27', '2026-05-29', '2026-08-31']},
    'budget': {'label': 'Union Budget', 'lag': 0, 'dates': ['2023-02-01', '2024-02-01', '2024-07-23', '2025-02-01', '2026-02-01']},
}
def _approx_dates():
    """Rule-based past dates (approximate): US jobs = first Friday; India PMI = first weekday; India CPI = 12th (4 PM)."""
    jobs, pmi, cpi = [], [], []
    for y in range(2023, 2027):
        for m in range(1, 13):
            d = dt.date(y, m, 1)
            if d >= dt.date(2026, 12, 1):
                break
            f = d + dt.timedelta(days=(4 - d.weekday()) % 7)
            jobs.append(f.isoformat())
            w = d
            while w.weekday() >= 5:
                w += dt.timedelta(days=1)
            pmi.append(w.isoformat())
            cpi.append(dt.date(y, m, 12).isoformat())
    return jobs, pmi, cpi


_J, _P, _C = _approx_dates()
EVENT_HIST['us_jobs'] = {'label': 'US jobs report', 'lag': 1, 'dates': _J, 'approx': True}
EVENT_HIST['india_pmi'] = {'label': 'India PMI release', 'lag': 0, 'dates': _P, 'approx': True}
EVENT_HIST['india_cpi'] = {'label': 'India inflation (CPI)', 'lag': 1, 'dates': _C, 'approx': True}

STUDY_INST = {'Nifty 50': '^NSEI', 'Bank Nifty': '^NSEBANK', 'PSU Banks': '^CNXPSUBANK', 'Realty': '^CNXREALTY', 'Auto': '^CNXAUTO',
              'IT': '^CNXIT', 'Metal': '^CNXMETAL', 'FMCG': '^CNXFMCG', 'Bitcoin': 'BTC-USD', 'Ethereum': 'ETH-USD', 'Gold': 'GC=F'}
GOLD_ETF = [('TATAGOLD', 'Tata Gold ETF'), ('GOLDBEES', 'Nippon India Gold BeES'), ('HDFCGOLD', 'HDFC Gold ETF'), ('SETFGOLD', 'SBI Gold ETF'),
            ('SILVERBEES', 'Nippon India Silver BeES'), ('TATSILV', 'Tata Silver ETF')]
GOLD_EVENTS = ('fomc', 'us_jobs')  # US events with history that move gold
INDEX_ETF = [('NIFTYBEES', 'Nippon Nifty 50 BeES (tracks Nifty)', '^NSEI'), ('BANKBEES', 'Nippon Bank BeES (tracks Bank Nifty)', '^NSEBANK')]
HOLDS = [1, 2, 3, 5, 10]


def _idx(df):
    i = pd.DatetimeIndex(df.index)
    return i.tz_localize(None) if i.tz is not None else i


def _stats(a):
    a = [x for x in a if x is not None and not math.isnan(x)]
    if not a:
        return None
    a = np.array(a) * 100
    return {'avg': round(float(a.mean()), 2), 'med': round(float(np.median(a)), 2), 'win': round(float((a > 0).mean() * 100)), 'n': int(len(a)),
            'best': round(float(a.max()), 2), 'worst': round(float(a.min()), 2)}


def study(df, dates, lag):
    """Buy at the close before the reaction session, sell after h sessions. Also the 3-day run-up into the event."""
    if df is None or len(df) < 60:
        return None
    ix, c = _idx(df), df['Close'].values.astype(float)
    pre, H = [], {h: [] for h in HOLDS}
    for d in dates:
        r = int(ix.searchsorted(pd.Timestamp(d), side='right' if lag else 'left'))
        if r < 4 or r >= len(c):
            continue
        e = c[r - 1]
        pre.append(e / c[r - 4] - 1)
        for h in HOLDS:
            if r + h - 1 < len(c):
                H[h].append(c[r + h - 1] / e - 1)
    if not pre:
        return None
    return {'pre': _stats(pre), 'h': {str(h): _stats(v) for h, v in H.items() if v}}


def _tgt_stop(atrp, h):
    if h <= 1:
        return min(max(1.4 * atrp, 2.0), 4.0), min(max(0.9 * atrp, 1.2), 3.5)
    if h <= 3:
        return min(max(1.7 * atrp, 2.5), 4.5), min(max(1.1 * atrp, 1.5), 4.5)
    if h <= 5:
        return min(max(2.2 * atrp, 3.0), 7.0), min(max(1.4 * atrp, 2.0), 5.5)
    return min(max(3.0 * atrp, 4.0), 10.0), min(max(1.8 * atrp, 2.5), 7.0)


def _tgt_stop_index(atrp, h):
    t, s = {1: (0.9, 0.6), 2: (1.2, 0.8), 3: (1.5, 1.0), 5: (2.0, 1.3), 10: (2.8, 1.8)}[h]
    return min(max(t * atrp / 0.9, 0.8), 3.5), min(max(s * atrp / 0.9, 0.6), 2.5)


def backtest(df, h, kind='stock', signal='breakout'):
    """Hit rate of 'target before stop within h sessions' on past days that matched the entry signal."""
    if df is None or len(df) < 120:
        return None
    hi, lo, c, v = (df[k].values.astype(float) for k in ('High', 'Low', 'Close', 'Volume'))
    n = len(c)
    tr = np.maximum(hi[1:] - lo[1:], np.maximum(abs(hi[1:] - c[:-1]), abs(lo[1:] - c[:-1])))
    atr = pd.Series(np.r_[np.nan, tr]).rolling(14).mean().values
    s50 = pd.Series(c).rolling(50).mean().values
    hh20 = pd.Series(hi).shift(1).rolling(20).max().values
    va = pd.Series(v).rolling(20).mean().values
    wins = losses = 0
    rets = []
    start = max(60, n - 520)
    i = start
    while i < n - 1:
        if math.isnan(atr[i]) or math.isnan(s50[i]):
            i += 1
            continue
        if signal == 'breakout':
            ok = c[i] > hh20[i] and c[i] > s50[i] and (v[i] > 1.2 * va[i] if va[i] else True)
        else:  # trend: index ETFs — close above 50-day average
            ok = c[i] > s50[i]
        if not ok:
            i += 1
            continue
        atrp = atr[i] / c[i] * 100
        t, s = (_tgt_stop_index if kind == 'index' else _tgt_stop)(atrp, h)
        tp, sp = c[i] * (1 + t / 100), c[i] * (1 - s / 100)
        res = None
        for j in range(i + 1, min(n, i + 1 + h)):
            if lo[j] <= sp:
                res = -s
                break
            if hi[j] >= tp:
                res = t
                break
        if res is None:
            if i + h >= n:
                break
            res = (c[min(n - 1, i + h)] / c[i] - 1) * 100
        else:
            wins += res > 0
            losses += res < 0
        rets.append(res)
        i += max(1, h) if signal == 'breakout' else 1
    if not rets:
        return None
    return {'hit': round(wins / len(rets) * 100), 'pos': round(sum(1 for r in rets if r > 0) / len(rets) * 100), 'stop': round(losses / len(rets) * 100), 'n': len(rets), 'avg': round(float(np.mean(rets)), 2)}


def build(prices, T, stocks, fc, now, demo, tech, yseries, demo_series, log, events_static, http=None):
    t0 = time.time()
    today = now.date().isoformat()
    soon = (now.date() + dt.timedelta(days=21)).isoformat()
    upcoming = sorted({e['type'] for e in events_static if today <= e['date'] <= soon and e['type'] in EVENT_HIST})
    # --- event studies
    series = {}
    for name, sym in STUDY_INST.items():
        series[name] = demo_series(sym, base=26000) if demo else yseries(sym, '5y')
    studies = {}
    for et, cfg in EVENT_HIST.items():
        inst = {}
        for name, d in series.items():
            if (et != 'fomc' and name in ('Bitcoin', 'Ethereum')) or (name == 'Gold' and et not in GOLD_EVENTS):
                continue
            s = study(d, cfg['dates'], cfg['lag'])
            if s:
                inst[name] = s
        studies[et] = {'label': cfg['label'], 'lag': cfg['lag'], 'events': len(cfg['dates']), 'last': cfg['dates'][-1], 'inst': inst, 'approx': bool(cfg.get('approx'))}
    log(f'trader: studies done ({time.time() - t0:.0f}s)')
    # gold / silver ETFs: price, 1-month change, and how each moved on past US events
    gold = {'list': [], 'react': {}}
    for sym, nm in GOLD_ETF:
        d = demo_series(sym, base=100) if demo else yseries(sym + '.NS', '5y')
        if d is None or len(d) < 30:
            continue
        c = d['Close'].values.astype(float)
        gold['list'].append({'s': sym, 'n': nm, 'px': round(float(c[-1]), 2), 'm1': round(float(c[-1] / c[-22] - 1) * 100, 2)})
        for et in GOLD_EVENTS:
            st = study(d, EVENT_HIST[et]['dates'], EVENT_HIST[et]['lag'])
            if st:
                gold['react'].setdefault(et, {})[sym] = {k: st['h'].get(k) for k in ('1', '3')}
    try:
        import scenarios
        scen = scenarios.build_all(prices, stocks, series, events_static, EVENT_HIST, None if demo else http, now, log, _idx)
    except Exception as e:  # never let the what-if block break the scan
        log(f'scenarios failed: {e}')
        scen = {}

    def ev_sens(df):
        out = {}
        for et in upcoming:
            cfg = EVENT_HIST[et]
            s = study(df, cfg['dates'], cfg['lag'])
            if s and s['h'].get('2') and s['h']['2']['n'] >= 4:
                out[et] = s['h']['2']
        return out

    # --- index ETFs
    index = []
    for sym, name, under in INDEX_ETF:
        df = prices.get(sym)
        if df is None:
            df = demo_series(sym + '.NS', base=280 if sym == 'NIFTYBEES' else 560) if demo else yseries(sym + '.NS', '3y')
        if df is None or len(df) < 120:
            continue
        t = tech(df)
        plan = {}
        for h in HOLDS:
            tg, st = _tgt_stop_index(t['atrp'], h)
            bt = backtest(df, h, 'index', 'trend')
            plan[str(h)] = {'tp': round(tg, 2), 'sp': round(st, 2), 'tg': round(t['px'] * (1 + tg / 100), 2), 'sl': round(t['px'] * (1 - st / 100), 2), 'bt': bt}
        up = t['d50'] and t['px'] > t['d50']
        why, risk = [], []
        (why if up else risk).append('Above its 50-day average — short-term trend up' if up else 'Below its 50-day average — trend is weak, size smaller')
        if t['rsi'] < 35:
            why.append(f'RSI {t["rsi"]:.0f}: oversold, a bounce zone')
        elif t['rsi'] > 70:
            risk.append(f'RSI {t["rsi"]:.0f}: stretched, pullback risk')
        index.append({'s': sym, 'n': name, 'under': under, 'px': round(t['px'], 2), 'atrp': round(t['atrp'], 2), 'rsi': round(t['rsi']), 'up': bool(up),
                      'r': {k: (round(v, 1) if v is not None else None) for k, v in t['r'].items()}, 'plan': plan, 'why': why, 'risk': risk, 'ev': ev_sens(df), 'sp': t['spark']})

    # --- volatile stocks ("rockets")
    by = {x['s']: x for x in stocks}
    cand = []
    for x in stocks:
        if (x.get('tv') or 0) < 3 or (x.get('px') or 0) < 30 or not (2.2 <= (x.get('atrp') or 0) <= 9) or x['s'] not in prices:
            continue
        S = x['_d']['S']
        sc = 0.35 * S.get('short', 50) + 0.25 * S.get('breakout', 40) + 0.2 * S.get('mom', 50) + 0.2 * S.get('trend', 50)
        cand.append((sc, x))
    cand.sort(key=lambda z: -z[0])
    cand = []  # volatile-only 'rockets' list retired: stock selection now comes only from the model's own analysis
    glob = {h: [0, 0] for h in HOLDS}
    rockets = []
    for sc, x in cand[:110]:
        df, t = prices[x['s']], T[x['s']]
        plan = {}
        for h in HOLDS:
            tg, st = _tgt_stop(t['atrp'], h)
            bt = backtest(df, h)
            if bt:
                glob[h][0] += bt['hit'] * bt['n'] / 100
                glob[h][1] += bt['n']
            plan[str(h)] = {'tp': round(tg, 2), 'sp': round(st, 2), 'tg': round(t['px'] * (1 + tg / 100), 2), 'sl': round(t['px'] * (1 - st / 100), 2), 'bt': bt}
        trig = float(df['High'].iloc[-21:-1].max()) * 1.002
        f = x['_d'].get('f') or {}
        why = []
        if t['brk20']:
            why.append('Broke above its 20-day high' + (f' on {t["volx"]:.1f}× normal volume' if t['volx'] > 1.3 else ''))
        if t['d50'] and t['px'] > t['d50']:
            why.append('Holding above the 50-day average')
        if x.get('rs', 0) >= 80:
            why.append(f'Stronger than {x["rs"]:.0f}% of NSE stocks')
        if 50 <= t['rsi'] <= 68:
            why.append(f'RSI {t["rsi"]:.0f} — strong but not overheated')
        if x['_d'].get('why', {}).get('1M'):
            why += [w for w in x['_d']['why']['1M'] if w not in why and not w.startswith('Stronger')][:1]
        risk = []
        if t['rsi'] > 72:
            risk.append(f'RSI {t["rsi"]:.0f}: overheated, pullbacks are common')
        if t['atrp'] > 5:
            risk.append(f'Very volatile: moves ~{t["atrp"]:.1f}% a day — keep size small')
        if x.get('ser') in ('BE', 'BZ'):
            risk.append(f'{x["ser"]} series: trade-to-trade — delivery only, no intraday')
        if (x.get('nfl') or 0) >= 2:
            risk.append(f'{x["nfl"]} red flags in the fundamentals checklist')
        if x.get('res') and today <= x['res'] <= soon:
            risk.append(f'Results due {x["res"]} — price can gap either way')
        rockets.append({'s': x['s'], 'n': x['n'], 'sec': x.get('sec'), 'ser': x.get('ser'), 'px': x['px'], 'atrp': x['atrp'], 'tv': x['tv'], 'rsi': x['rsi'],
                        'brk': bool(t['brk20']), 'trig': round(trig, 2), 'score': round(sc), 'plan': plan, 'why': why[:4], 'risk': risk, 'ev': ev_sens(df),
                        'res': x.get('res'), 'r': x['r'], 'sp': t['spark'], 'mcap': x.get('mcap')})
        if time.time() - t0 > 900:
            break
    gl = {str(h): (round(v[0] / v[1] * 100) if v[1] else None) for h, v in glob.items()}
    log(f'trader: {len(rockets)} rockets ({time.time() - t0:.0f}s)')

    # --- results inside the next 2 weeks: how violently did the stock react to past results?
    results = []
    rs = [x for x in stocks if x.get('res') and today <= x['res'] <= soon and (x.get('tv') or 0) >= 2 and x['s'] in prices]
    rs.sort(key=lambda x: x['res'])
    for x in rs[:60]:
        if time.time() - t0 > 1300:
            break
        hist = []
        if not demo:
            try:
                import yfinance as yf
                ed = yf.Ticker(x['s'] + '.NS').get_earnings_dates(limit=16)
                if ed is not None and len(ed):
                    hist = sorted({pd.Timestamp(d).tz_localize(None).normalize() if pd.Timestamp(d).tzinfo else pd.Timestamp(d).normalize() for d in ed.index if pd.Timestamp(d).tz_localize(None) < pd.Timestamp(today)})[-10:]
            except Exception as e:
                log('WARN earnings dates', x['s'], str(e)[:80])
            time.sleep(0.4)
        else:
            hist = [pd.Timestamp(today) - pd.Timedelta(days=91 * k) for k in range(1, 9)]
        df = prices[x['s']]
        ix, c = _idx(df), df['Close'].values.astype(float)
        moves = []
        for d in hist:
            r = int(ix.searchsorted(d, side='left'))
            if 1 <= r < len(c) - 1:
                moves.append(c[r + 1] / c[r - 1] - 1)
        if len(moves) < 3:
            continue
        m = np.array(moves) * 100
        results.append({'s': x['s'], 'n': x['n'], 'res': x['res'], 'px': x['px'], 'atrp': x['atrp'], 'avgabs': round(float(np.abs(m).mean()), 1),
                        'up': int((m > 0).sum()), 'cnt': int(len(m)), 'avg': round(float(m.mean()), 1), 'big': round(float(np.abs(m).max()), 1),
                        'last': [round(float(v), 1) for v in m[-6:]], 'ck': x.get('ckS'), 'hz3': x['hz'].get('3M')})
    results.sort(key=lambda z: z['res'])
    log(f'trader: {len(results)} results plays ({time.time() - t0:.0f}s)')
    return {'studies': studies, 'scen': scen, 'gold': gold, 'upcoming': upcoming, 'index': index, 'rockets': rockets, 'global_hit': gl, 'results': results, 'holds': HOLDS}


def reactions(df, dates, lag, h):
    """Per-event returns: buy the close before the reaction session, sell h sessions later."""
    if df is None or len(df) < 60:
        return []
    ix, c = _idx(df), df['Close'].values.astype(float)
    out = []
    for d in dates:
        r = int(ix.searchsorted(pd.Timestamp(d), side='right' if lag else 'left'))
        if 1 <= r and r + h - 1 < len(c):
            out.append((d, c[r + h - 1] / c[r - 1] - 1))
    return out


def _score(rets):
    a = np.array(rets) * 100
    n, wins = len(a), (a > 0).sum()
    bw = (wins + 3) / (n + 6) * 100
    return (bw - 50) * 0.08 + float(np.median(a)) * 0.5 + float(a.mean()) * 0.3, bw, a


def event_stocks(prices, stocks, now, log, events_static, days=14, top=25):
    """For each upcoming event type, rank liquid stocks by how they behaved around past events of that type,
    with a luck check: rank on older events, then see if those stocks still beat the market on the most recent ones."""
    t0 = time.time()
    today = now.date().isoformat()
    soon = (now.date() + dt.timedelta(days=days)).isoformat()
    # Build for every event type with history (not just ones in the next `days`), so tapping any event shows stocks.
    types = sorted(EVENT_HIST)
    liquid = [x for x in stocks if (x.get('tv') or 0) >= 2 and (x.get('px') or 0) >= 10 and x['s'] in prices]
    out = {}
    for et in types:
        cfg = EVENT_HIST[et]
        # include past dates from the static calendar too, so the history grows as events pass
        past = sorted({d for d in cfg['dates'] if d < today} | {(e['date'] if et != 'fomc' else (dt.date.fromisoformat(e['date']) - dt.timedelta(days=1)).isoformat()) for e in events_static if e.get('type') == et and e['date'] < today})
        k_test = 4 if len(past) < 30 else 8
        test_dates = set(past[-k_test:])
        rows, val = [], {}
        for h in (1, 3):
            train_rank, test_by = [], {}
            for x in liquid:
                rs = reactions(prices[x['s']], past, cfg['lag'], h)
                if len(rs) < 8:
                    continue
                tr = [r for d, r in rs if d not in test_dates]
                te = [r for d, r in rs if d in test_dates]
                if len(tr) >= 6 and te:
                    train_rank.append((_score(tr)[0], x['s']))
                    test_by[x['s']] = float(np.mean(te)) * 100
                sc, bw, a = _score([r for _, r in rs])
                rows.append({'s': x['s'], 'n': x['n'], 'sec': x.get('sec'), 'px': x['px'], 'atrp': x.get('atrp'), 'h': h, 'win': round(float((a > 0).mean() * 100)), 'bw': round(bw),
                             'avg': round(float(a.mean()), 2), 'med': round(float(np.median(a)), 2), 'worst': round(float(a.min()), 2), 'best': round(float(a.max()), 2), 'cnt': int(len(a)),
                             'score': round(sc, 3), 'last': [round(float(r) * 100, 1) for _, r in rs[-5:]]})
            if train_rank and test_by:
                train_rank.sort(reverse=True)
                topS = [s for _, s in train_rank[:top] if s in test_by]
                allv = list(test_by.values())
                tv = [test_by[s] for s in topS]
                val[str(h)] = {'events': len(test_dates), 'top_avg': round(float(np.mean(tv)), 2), 'all_avg': round(float(np.mean(allv)), 2),
                               'top_win': round(float(np.mean([v > 0 for v in tv]) * 100)), 'held': bool(np.mean(tv) - np.mean(allv) > 0.3)}
        best = {}
        for r in sorted(rows, key=lambda r: -r['score']):
            if r['s'] not in best and r['cnt'] >= 10:
                best[r['s']] = r
        up = [r for r in best.values() if r['avg'] > 0 and r['bw'] >= 55][:top]
        dn = sorted([r for r in best.values() if r['avg'] < 0], key=lambda r: r['score'])[:8]
        out[et] = {'up': up, 'down': dn, 'label': cfg['label'], 'approx': bool(cfg.get('approx')), 'check': val}
    log(f'trader: event stocks for {types} ({time.time() - t0:.0f}s)')
    return out
