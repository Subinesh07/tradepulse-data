"""News radar: business headlines that can move NSE stocks.

Reads Google News (India) for market, company and theme searches, links each headline to the NSE companies it
names and to themes with known listed beneficiaries (box office -> multiplexes, monsoon -> fertilisers, ...),
then measures what those stocks actually did on the news session (move and volume vs normal).
A rolling history (data/news_hist.json) lets the app show how each kind of news has moved stocks before.
Headlines that touch no listed company (a local incident, say) are dropped: they don't move NSE prices.
"""
import re, json, os, html, datetime as dt
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
import numpy as np
import pandas as pd

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
GN = 'https://news.google.com/rss/search?q={q}+when:3d&hl=en-IN&gl=IN&ceid=IN:en'

QUERIES = [
    'NSE stocks in news today', 'shares surge OR jump NSE', 'shares slump OR tank NSE', 'bags order shares', 'stocks to watch today',
    'box office collection', 'film release theatres', 'monsoon IMD forecast', 'crude oil price India', 'gold price today India',
    'heatwave power demand India', 'defence ministry order', 'railway order shares', 'plant fire OR explosion OR strike shares',
    'Tamil Nadu investment plant', 'government approves scheme sector', 'SEBI order company', 'US Fed gold rupee',
]

# theme -> (emoji, label, headline regex, NSE symbols that usually react)
THEMES = {
    'movies': ('🎬', 'Movies & box office', r'box office|movie release|film release|theatrical|blockbuster|multiplex|ott release',
               ['PVRINOX', 'SUNTV', 'SAREGAMA', 'TIPSMUSIC', 'PFOCUS', 'BALAJITELE', 'UFO']),
    'monsoon': ('🌧️', 'Monsoon & rain', r'monsoon|rainfall|\bimd\b|drought|deficient rain|cyclone',
                ['CHAMBLFERT', 'COROMANDEL', 'RALLIS', 'DHANUKA', 'PIIND', 'UPL', 'ESCORTS', 'VSTTILLERS', 'EIDPARRY']),
    'crude': ('🛢️', 'Crude oil', r'crude|brent|opec|oil price',
              ['BPCL', 'HINDPETRO', 'IOC', 'ONGC', 'OIL', 'ASIANPAINT', 'BERGEPAINT', 'INDIGO']),
    'gold': ('🥇', 'Gold price', r'gold price|gold rate|bullion|gold hits|gold falls|gold slips|gold jumps',
             ['TITAN', 'KALYANKJIL', 'SENCO', 'THANGAMAYL', 'MUTHOOTFIN', 'MANAPPURAM']),
    'heat': ('🔥', 'Heatwave & power demand', r'heatwave|heat wave|power demand|peak demand|temperature soars',
             ['VOLTAS', 'BLUESTARCO', 'HAVELLS', 'WHIRLPOOL', 'AMBER', 'VBL', 'NTPC', 'TATAPOWER']),
    'defence': ('🛡️', 'Defence orders', r'defen[cs]e (ministry|order|contract|deal)|\bmod\b order|missile|fighter jet',
                ['HAL', 'BEL', 'BDL', 'MAZDOCK', 'COCHINSHIP', 'DATAPATTNS', 'GRSE', 'ASTRAMICRO']),
    'rail': ('🚆', 'Railways', r'railway|vande bharat|indian railways|rail order|metro (rail|project)',
             ['IRFC', 'RVNL', 'IRCON', 'RAILTEL', 'TITAGARH', 'JWL', 'TEXRAIL', 'IRCTC']),
    'travel': ('✈️', 'Travel & tourism', r'tourist|tourism|hotel occupancy|air traffic|holiday season|travel demand',
               ['IRCTC', 'INDHOTEL', 'EIHOTEL', 'LEMONTREE', 'CHALET', 'EASEMYTRIP', 'THOMASCOOK', 'INDIGO']),
    'incident': ('⚠️', 'Accidents & strikes', r'\bfire\b|explosion|blast|accident|strike|lockout|shutdown|raid',
                 []),
}

STOP_SYM = {'GOLD', 'IT', 'AI', 'IPO', 'NSE', 'SIP', 'ETF', 'USA', 'RBI', 'GDP', 'TV', 'EMI', 'NRI', 'PSU', 'FII', 'DII', 'BANK', 'TAX',
            'GST', 'CEO', 'LIVE', 'NEWS', 'WAR', 'BEST', 'TOP', 'NEW', 'OIL', 'SBI', 'IMD', 'MOD', 'BSE', 'SEBI', 'FMCG', 'HUGE', 'TODAY', 'INDIA'}
STOP_W = {'anand', 'gandhi', 'silver', 'golden', 'money', 'market', 'markets', 'stock', 'stocks', 'share', 'shares', 'bharat', 'tamil', 'nifty',
          'india', 'indian', 'global', 'world', 'great', 'super', 'smart', 'power', 'energy', 'capital', 'finance', 'royal', 'prime', 'national',
          'metal', 'universal', 'state', 'united', 'premier', 'standard', 'general', 'central', 'modern', 'future', 'first', 'asian', 'eastern',
          'western', 'southern', 'northern', 'hindustan', 'gujarat', 'kerala', 'madras', 'bombay', 'delhi', 'oriental', 'reliance', 'adani', 'tata',
          'retail', 'motors', 'steel', 'cement', 'pharma', 'chemicals', 'textiles', 'foods', 'auto', 'housing', 'solar', 'green', 'infra', 'electric', 'engineering', 'hotels'}
ALIAS = {'reliance': 'RELIANCE', 'airtel': 'BHARTIARTL', 'sbi': 'SBIN', 'l&t': 'LT', 'larsen': 'LT', 'm&m': 'M&M', 'mahindra': 'M&M', 'infosys': 'INFY', 'wipro': 'WIPRO', 'zomato': 'ETERNAL', 'paytm': 'PAYTM', 'nykaa': 'NYKAA'}


def _matcher(stocks):
    phrase, single, sym = {}, {}, {}
    for x in stocks:
        s = x['s']
        if s not in STOP_SYM and len(s) >= 3 and not s.isdigit():
            sym[s] = s
        w = [t for t in re.sub(r'\b(limited|ltd|industries|the|company|corporation|of|and|india)\b|[^a-z ]', ' ', (x.get('n') or '').lower()).split() if len(t) > 1]
        if len(w) >= 2:
            phrase.setdefault(w[0] + ' ' + w[1], s)
        if w and len(w[0]) >= 5 and w[0] not in STOP_W and (x.get('tv') or 0) >= 20:
            single.setdefault(w[0], s)
    return phrase, single, sym


def _match(title, m):
    phrase, single, sym = m
    low = ' ' + re.sub(r'[^a-z& ]', ' ', title.lower()) + ' '
    found, firsts = [], set()
    for a, s in ALIAS.items():
        if ' ' + a + ' ' in low and (s in sym or s in phrase.values()) and s not in found:
            found.append(s)
            firsts.add(a)
    for ph, s in phrase.items():  # two-word company names first; they beat a bare first-word match
        if ' ' + ph + ' ' in low and s not in found:
            found.append(s)
            firsts.add(ph.split()[0])
    for tok in re.findall(r'[A-Za-z&]{3,}', title):
        if tok.isupper():
            s = sym.get(tok)
        else:
            s = None if tok.lower() in firsts else single.get(tok.lower())
        if s and s not in found:
            found.append(s)
    return found[:5]


def _fetch(http, q, log):
    try:
        r = http(GN.format(q=q.replace(' ', '+')), timeout=20)
        root = ET.fromstring(r.content)
    except Exception as e:
        log(f'news: {q!r} failed ({e})')
        return []
    out = []
    for it in root.iter('item'):
        t = html.unescape(it.findtext('title') or '')
        src = it.findtext('source') or ''
        if src and t.endswith(' - ' + src):
            t = t[: -len(src) - 3]
        try:
            ts = parsedate_to_datetime(it.findtext('pubDate')).astimezone(IST)
        except Exception:
            continue
        out.append({'t': t.strip(), 'src': src, 'u': it.findtext('link') or '', 'ts': ts})
    return out


def _session(ts, idx):
    """The NSE session that could first react: same day if published before 15:30 IST on a trading day, else the next one."""
    d = ts.date() if ts.time() < dt.time(15, 30) else ts.date() + dt.timedelta(days=1)
    i = int(idx.searchsorted(pd.Timestamp(d), side='left'))
    return i if i < len(idx) else None


def _react(df, ts):
    if df is None or len(df) < 25:
        return None
    ix = pd.DatetimeIndex(df.index)
    ix = ix.tz_localize(None) if ix.tz is not None else ix
    i = _session(ts, ix)
    if i is None or i < 21:
        return {'pending': True}
    c, v = df['Close'].values.astype(float), df['Volume'].fillna(0).values.astype(float)
    base = v[i - 20:i].mean()
    return {'d': ix[i].date().isoformat(), 'ret': round(float(c[i] / c[i - 1] - 1) * 100, 2),
            'volx': round(float(v[i] / base), 1) if base > 0 else None}


def build(prices, stocks, http, now, log, data_dir, demo=False):
    now = now.astimezone(IST) if now.tzinfo else now.replace(tzinfo=IST)
    if demo or not http:
        return {'items': [], 'themes': {}}
    by = {x['s']: x for x in stocks}
    m = _matcher(stocks)
    import time
    seen, items = set(), []
    for q in QUERIES:
        time.sleep(1.5)  # Google News rate-limits bursts
        for n in _fetch(http, q, log):
            key = re.sub(r'\W+', '', n['t'].lower())[:80]
            if key in seen or (now - n['ts']).days > 3:
                continue
            seen.add(key)
            low = n['t'].lower()
            th = [k for k, (_, _, rx, _) in THEMES.items() if re.search(rx, low)]
            syms = _match(n['t'], m)
            if not syms:  # a theme with listed names: attach them (only when no company is named)
                for k in th:
                    syms += [s for s in THEMES[k][3] if s in by and s not in syms]
                syms = syms[:6]
            syms = [s for s in syms if s in by]
            if not syms:
                continue  # touches no listed company → can't move NSE stocks
            st = []
            for s in syms:
                r = _react(prices.get(s), n['ts']) or {}
                st.append({'s': s, 'n': by[s]['n'], 'px': by[s].get('px')} | r)
            direct = bool(_match(n['t'], m))
            # theme-linked stocks only count when volume says the market noticed
            moved = [abs(x['ret']) * min(x.get('volx') or 1, 5) for x in st if 'ret' in x and (direct or (x.get('volx') or 0) >= 1.5)]
            items.append({'t': n['t'], 'src': n['src'], 'u': n['u'], 'at': n['ts'].strftime('%Y-%m-%dT%H:%M'), 'th': th,
                          'direct': direct, 'stocks': st, 'impact': round(max(moved), 2) if moved else 0})
    # one card per theme for theme-only stories (ten box-office headlines are one event for PVR INOX)
    keep, by_theme = [], {}
    for it in sorted(items, key=lambda x: x['at'], reverse=True):
        if it['direct'] or not it['th']:
            keep.append(it)
        elif it['th'][0] in by_theme:
            by_theme[it['th'][0]]['more'] = by_theme[it['th'][0]].get('more', 0) + 1
        else:
            by_theme[it['th'][0]] = it
            keep.append(it)
    items = keep
    items.sort(key=lambda x: x['at'], reverse=True)
    items.sort(key=lambda x: -x['impact'])  # biggest measured moves first, newest first among equals
    items = items[:60]
    # rolling history → how each theme's news has moved its stocks so far
    hp = os.path.join(data_dir, 'news_hist.json')
    try:
        hist = json.load(open(hp))
    except Exception:
        hist = []
    have = {h['k'] for h in hist}
    for it in items:
        k = re.sub(r'\W+', '', it['t'].lower())[:80]
        rs = [x['ret'] for x in it['stocks'] if 'ret' in x]
        if k in have or not rs:
            continue
        hist.append({'k': k, 'at': it['at'], 'th': it['th'], 'direct': it['direct'], 'ret': round(float(np.mean(rs)), 2),
                     'abs': round(float(np.mean(np.abs(rs))), 2)})
    cut = (now - dt.timedelta(days=180)).strftime('%Y-%m-%d')
    hist = [h for h in hist if h['at'] >= cut]
    with open(hp, 'w') as f:
        json.dump(hist, f, separators=(',', ':'))
    themes = {}
    for k, (e, lab, _, syms) in THEMES.items():
        H = [h for h in hist if k in h['th']]
        themes[k] = {'e': e, 'label': lab, 'syms': [s for s in syms if s in by], 'n': len(H),
                     'avg_abs': round(float(np.mean([h['abs'] for h in H])), 2) if H else None,
                     'up': round(float(np.mean([h['ret'] > 0 for h in H]) * 100)) if H else None}
    log(f'news: {len(items)} items linked to NSE stocks, history {len(hist)}')
    return {'items': items, 'themes': themes}
