"""TradePulse prediction engine v3 (stocks only).

For every liquid NSE stock and every past day: ~75 indicator features (no look-ahead) and the realised result of the
exact trade rule (buy at the next open; target / stop / trailing stop / time exit; gaps exit at the real open price).
Several algorithms compete (gradient boosting, LightGBM ranking, random forest, a linear rank model, and a blend).
learn.py picks the champion every week on years the models never saw; this file trains it nightly and scores today.
"""
import json, math, os, time
import numpy as np
import pandas as pd

CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'config.json')
DEFAULT = {  # starting rules; learn.py re-tests them every week and may replace any field
    'day': {'H': 1, 'tm': 1.2, 'sm': 0.8, 'trm': None, 'k': 3, 'filter': 'all', 'hl': 365, 'gap': 1.0, 'algo': 'hgb', 'avoid': []},
    'week': {'H': 5, 'tm': None, 'sm': 1.8, 'trm': None, 'k': 10, 'filter': 'breadth50', 'hl': None, 'gap': None, 'algo': 'hgb', 'avoid': []},
    'month': {'H': 21, 'tm': None, 'sm': 3.0, 'trm': None, 'k': 5, 'filter': 'breadth50', 'hl': None, 'gap': None, 'algo': 'hgb', 'avoid': []},
}
COST = {'day': 0.10, 'week': 0.25, 'month': 0.25}  # % round trip: intraday (MIS) ≈0.1%, delivery ≈0.25%


def load_cfg():
    cfg = {hz: dict(v) for hz, v in DEFAULT.items()}
    try:
        c = json.load(open(CFG_PATH))
        for hz in cfg:
            cfg[hz].update({k: v for k, v in c.get('rules', {}).get(hz, {}).items() if k in cfg[hz]})
    except Exception:
        pass
    return cfg


CFG = load_cfg()

# ------------------------------------------------------------------ features
BASE_FEATS = ['r1', 'r2', 'r5', 'r10', 'r21', 'r63', 'r126', 'd_hi20', 'd_hi250', 'd_lo20', 'd_lo250', 'c_s20', 'c_s50', 'c_s200', 's50_s200', 'e9_21',
              'rsi', 'rsi2', 'stoch', 'mfi', 'cmf', 'obv_s', 'macd', 'macd_h', 'adx', 'di', 'st_dir', 'st_dist', 'bb_pb', 'bb_w', 'bb_sq', 'kc_pos',
              'atrp', 'atr_r', 'vol20', 'r1_z', 'vr5', 'vr1', 'vol_up', 'rng', 'clv', 'gap', 'body', 'uwick', 'lwick', 'nr7', 'inside', 'streak',
              'brk_age', 'dc_pos', 'vwap20', 'ltv', 'up_days10']
XS_FEATS = ['rs126', 'rs21', 'rs5', 'rvr1', 'ratr', 'sec21', 'sec5', 'sec_rank']
MKT_FEATS = ['mkt5', 'mkt21', 'mkt_up', 'mkt_s50', 'breadth', 'breadth_ch', 'adv', 'vix', 'vix_ch']
FEATS = BASE_FEATS + XS_FEATS + MKT_FEATS


def _rsi(c, p):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / p, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _supertrend(h, l, c, atr, mult=3.0):
    hl2 = (h + l) / 2
    ub, lb = (hl2 + mult * atr).values, (hl2 - mult * atr).values
    cc = c.values
    n = len(cc)
    d = np.ones(n)
    fu, fl = ub.copy(), lb.copy()
    for i in range(1, n):
        if np.isnan(ub[i]) or np.isnan(fu[i - 1]):
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cc[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cc[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = 1 if cc[i] > fu[i - 1] else (-1 if cc[i] < fl[i - 1] else d[i - 1])
    line = np.where(d > 0, fl, fu)
    return d, (cc - line) / cc


def features(df):
    o, h, l, c, v = (df[k].astype(float) for k in ('Open', 'High', 'Low', 'Close', 'Volume'))
    v = v.fillna(0)
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 5, 10, 21, 63, 126):
        f[f'r{k}'] = c / c.shift(k) - 1
    hi20, hi250, lo20, lo250 = h.rolling(20).max(), h.rolling(250, min_periods=120).max(), l.rolling(20).min(), l.rolling(250, min_periods=120).min()
    f['d_hi20'], f['d_hi250'], f['d_lo20'], f['d_lo250'] = c / hi20 - 1, c / hi250 - 1, c / lo20 - 1, c / lo250 - 1
    s20, s50, s200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200, min_periods=120).mean()
    f['c_s20'], f['c_s50'], f['c_s200'], f['s50_s200'] = c / s20 - 1, c / s50 - 1, c / s200 - 1, s50 / s200 - 1
    f['e9_21'] = ema(c, 9) / ema(c, 21) - 1
    f['rsi'], f['rsi2'] = _rsi(c, 14), _rsi(c, 2)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    f['stoch'] = (c - ll) / (hh - ll).replace(0, np.nan)
    tp = (h + l + c) / 3
    mf = tp * v
    pos, neg = mf.where(tp > tp.shift(), 0).rolling(14).sum(), mf.where(tp < tp.shift(), 0).rolling(14).sum()
    f['mfi'] = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    f['cmf'] = (mfm.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    va20 = v.rolling(20).mean().replace(0, np.nan)
    f['obv_s'] = (obv - obv.shift(10)) / (va20 * 10)
    macd = ema(c, 12) - ema(c, 26)
    f['macd'], f['macd_h'] = macd / c, (macd - ema(macd, 9)) / c
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    atrw = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    pdi, mdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atrw, 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atrw
    f['adx'] = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).ewm(alpha=1 / 14, adjust=False).mean()
    f['di'] = (pdi - mdi) / 100
    f['st_dir'], f['st_dist'] = _supertrend(h, l, c, tr.rolling(10).mean())
    sd = c.rolling(20).std()
    f['bb_pb'] = (c - (s20 - 2 * sd)) / (4 * sd).replace(0, np.nan)
    f['bb_w'] = 4 * sd / s20
    f['bb_sq'] = f['bb_w'] / f['bb_w'].rolling(120, min_periods=60).min() - 1
    f['kc_pos'] = (c - ema(c, 20)) / (2 * atr).replace(0, np.nan)
    f['atrp'] = atr / c * 100
    f['atr_r'] = tr.rolling(5).mean() / atr
    dr = c.pct_change()
    f['vol20'] = dr.rolling(20).std() * math.sqrt(252)
    f['r1_z'] = dr / dr.rolling(20).std().replace(0, np.nan)
    f['vr5'], f['vr1'] = np.log1p(v.rolling(5).mean() / va20), np.log1p(v / va20)
    f['vol_up'] = (v.where(c > c.shift(), 0)).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    f['rng'] = (h - l) / c
    f['clv'] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f['gap'] = o / c.shift() - 1
    f['body'], f['uwick'], f['lwick'] = (c - o) / c, (h - np.maximum(o, c)) / c, (np.minimum(o, c) - l) / c
    rg = h - l
    f['nr7'] = (rg <= rg.rolling(7).min()).astype(float)
    f['inside'] = ((h < h.shift()) & (l > l.shift())).astype(float)
    sg = np.sign(c.diff()).fillna(0)
    grp = (sg != sg.shift()).cumsum()
    f['streak'] = sg * (sg.groupby(grp).cumcount() + 1)
    brk = (c >= h.shift(1).rolling(20).max()).astype(float)
    g2 = (brk == 1).cumsum()
    f['brk_age'] = brk.groupby(g2).cumcount().where(g2 > 0, 60).clip(upper=60)
    l55, h55 = l.rolling(55).min(), h.rolling(55).max()
    f['dc_pos'] = (c - l55) / (h55 - l55).replace(0, np.nan)
    f['vwap20'] = c / ((c * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)) - 1
    f['ltv'] = np.log10((c * v).rolling(20).mean().clip(lower=1))
    f['up_days10'] = (c.diff() > 0).rolling(10).sum()
    f['tv'] = (c * v).rolling(20).mean() / 1e7  # ₹ Cr / day (eligibility, not a feature)
    f['px'] = c
    return f


def geo_pct(g, atrp):
    """ATR-multiples -> target / stop / trailing-stop in % of entry (nan = not used)."""
    a = np.clip(np.nan_to_num(np.asarray(atrp, dtype=float), nan=2.0), 0.8, 8.0)
    fn = lambda m: a * m if m else np.full(np.shape(a), np.nan)
    return fn(g.get('tm')), fn(g.get('sm')), fn(g.get('trm'))


def simulate(OW, HW, LW, CW, T, S, TR=None):
    """Realistic exits. Row = one trade; windows of H sessions starting at the entry session (entry = its open).
    A gap through the stop/target exits at that session's OPEN; stop is checked before target (conservative);
    a trailing stop rises with the highest high of earlier sessions; else exit at the last close.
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


def labels(df, atrp, geoms):
    """For every day t: buy at the open of t+1 and trade geometry g. Returns {name: realised return % (nan at the end)}."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    o, h, l, c = (df[k].values.astype(float) for k in ('Open', 'High', 'Low', 'Close'))
    n = len(c)
    out = {}
    for name, g in geoms.items():
        H = g['H']
        ret = np.full(n, np.nan)
        m = n - H - 1
        if m > 1:
            W = [swv(x[1:], H)[:m] for x in (o, h, l, c)]
            T, S, TR = geo_pct(g, atrp[:m])
            r, _ = simulate(*W, T, S, TR)
            ok = np.isfinite(W[0][:, 0]) & (W[0][:, 0] > 0)
            ret[:m] = np.where(ok, r, np.nan)
        out[name] = ret
    return out


def market_frame(nifty, vix):
    n = nifty.copy()
    n.index = pd.to_datetime(n.index).tz_localize(None).normalize()
    nc = n['Close'].astype(float)
    mk = pd.DataFrame({'mkt5': nc / nc.shift(5) - 1, 'mkt21': nc / nc.shift(21) - 1, 'mkt_up': (nc > nc.rolling(200).mean()).astype(float),
                       'mkt_s50': nc / nc.rolling(50).mean() - 1})
    if vix is not None and len(vix):
        vx = vix.copy()
        vx.index = pd.to_datetime(vx.index).tz_localize(None).normalize()
        vc = vx['Close'].astype(float).reindex(mk.index).ffill()
        mk['vix'], mk['vix_ch'] = vc, vc / vc.shift(5) - 1
    else:
        mk['vix'], mk['vix_ch'] = np.nan, np.nan
    return mk


def build_panel(prices, sectors, nifty, log, min_tv=1.0, min_px=10, geoms=None, vix=None):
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
            f['gapn'] = (df['Open'].astype(float).shift(-1) / df['Close'].astype(float) - 1) * 100  # next open vs signal close (entry rule only, never a feature)
            f = f.iloc[200:]
            num = f.select_dtypes('number').columns
            f[num] = f[num].astype(np.float32)
            f['s'] = s
            f['sec'] = sectors.get(s) or ''
            frames.append(f)
        except Exception as e:
            log('WARN feat', s, e)
    P = pd.concat(frames)
    P.index.name = 'date'
    P = P.reset_index()
    P['date'] = pd.to_datetime(P['date']).dt.tz_localize(None).dt.normalize()
    P = P.replace([np.inf, -np.inf], np.nan)
    # cross-sectional (computed on the whole market, before the liquidity filter)
    g = P.groupby('date')
    P['rs126'], P['rs21'], P['rs5'] = g['r126'].rank(pct=True), g['r21'].rank(pct=True), g['r5'].rank(pct=True)
    P['rvr1'], P['ratr'] = g['vr1'].rank(pct=True), g['atrp'].rank(pct=True)
    has = P['sec'] != ''
    for k, src in (('sec21', 'r21'), ('sec5', 'r5')):
        med = P[has].groupby(['date', 'sec'])[src].transform('median')
        P[k] = (P[src] - med).where(has, 0).fillna(0)
    sm = P[has].groupby(['date', 'sec'])['r21'].median().rename('sm').reset_index()
    sm['sec_rank'] = sm.groupby('date')['sm'].rank(pct=True)
    P = P.merge(sm[['date', 'sec', 'sec_rank']], on=['date', 'sec'], how='left')
    P['sec_rank'] = P['sec_rank'].fillna(0.5)
    br = P.groupby('date').agg(breadth=('c_s50', lambda x: (x > 0).mean()), adv=('r1', lambda x: (x > 0).mean()))
    br['breadth_ch'] = br['breadth'] - br['breadth'].shift(5)
    P = P.merge(br, left_on='date', right_index=True, how='left')
    P = P.merge(market_frame(nifty, vix), left_on='date', right_index=True, how='left')
    P[MKT_FEATS] = P[MKT_FEATS].astype(np.float32)
    P = P[(P['tv'] >= min_tv) & (P['px'] >= min_px)].reset_index(drop=True)
    for c in FEATS:
        if P[c].isna().all():
            log('WARN feature missing everywhere, set to 0:', c)
            P[c] = np.float32(0)
    log(f'model: panel {len(P):,} rows, {P["s"].nunique()} stocks, {len(FEATS)} features ({time.time() - t0:.0f}s)')
    return P


# ------------------------------------------------------------------ rules applied at entry
AVOID = {  # conditions the learner may switch off if picks keep losing in them (every test year)
    'gap_up2': ('opens >2% above the signal close', lambda d: d['gapn'] > 2),
    'gap_dn1': ('opens >1% below the signal close', lambda d: d['gapn'] < -1),
    'rsi75': ('RSI above 75 (overheated)', lambda d: d['rsi'] > 75),
    'rsi40': ('RSI below 40', lambda d: d['rsi'] < 40),
    'atr5': ('very volatile (ATR > 5%)', lambda d: d['atrp'] > 5),
    'weak_mkt': ('Nifty below its 200-day average', lambda d: d['mkt_up'] < 0.5),
    'run25': ('already up >25% in a month', lambda d: d['r21'] > 0.25),
    'fall10': ('fell >10% last week', lambda d: d['r5'] < -0.10),
    'vspike3': ('volume spike >3× average', lambda d: d['vr1'] > math.log1p(3)),
    'below200': ('below its 200-day average', lambda d: d['c_s200'] < 0),
    'vix20': ('India VIX above 20 (fearful market)', lambda d: d['vix'] > 20),
    'st_down': ('Supertrend pointing down', lambda d: d['st_dir'] < 0),
    'adx_lo': ('no trend (ADX below 15)', lambda d: d['adx'] < 15),
}


def tradable(df, hz, cfg=None):
    c = cfg or CFG[hz]
    m = np.ones(len(df), bool)
    if c.get('filter') == 'breadth50':
        m &= df['breadth'].values > 0.5
    if c.get('gap') is not None:
        m &= ~(df['gapn'].values > c['gap'])
    for a in c.get('avoid') or []:
        if a in AVOID:
            m &= ~np.asarray(AVOID[a][1](df), bool)
    return m


# ------------------------------------------------------------------ algorithms
ALGOS = ['hgb', 'lgb_rank', 'rf', 'ridge', 'blend']
ALGO_LABEL = {'hgb': 'gradient boosting', 'lgb_rank': 'LightGBM ranker', 'rf': 'random forest', 'ridge': 'linear rank model', 'blend': 'blend of all four'}


def weights(dates, hl):
    if not hl:
        return None
    age = (dates.max() - dates).dt.days.values
    return 0.5 ** (age / hl)


def _xrank(df, feats):
    return df.groupby('date')[feats].rank(pct=True).fillna(0.5).astype(np.float32)


def fit_predict(algo, tr, te, col, hl, feats=None, seed=1):
    """Train on `tr`, return a score for each row of `te` (higher = better). Scores are comparable within a day."""
    feats = feats or FEATS
    y = tr[col].clip(-15, 25)
    w = weights(tr['date'], hl)
    if algo == 'hgb':
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=1.0, random_state=seed)
        return m.fit(tr[feats], y, sample_weight=w).predict(te[feats])
    if algo == 'lgb_rank':
        import lightgbm as lgb
        t2 = tr.assign(_w=w if w is not None else 1.0).sort_values('date')
        rel = t2.groupby('date')[col].rank(pct=True).fillna(0.5)
        rel = np.minimum((rel * 10).astype(int), 9)
        grp = t2.groupby('date', sort=True).size().values
        m = lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=300, subsample=0.7, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1, lambdarank_truncation_level=30)
        m.fit(t2[feats], rel, group=grp, sample_weight=None if w is None else t2['_w'].values)
        return m.predict(te[feats])
    if algo == 'rf':
        from sklearn.ensemble import ExtraTreesRegressor
        t2 = tr.sample(min(len(tr), 350000), random_state=seed)
        w2 = None if hl is None else weights(t2['date'], hl)
        m = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=300, max_features=0.3, n_jobs=-1, random_state=seed)
        return m.fit(t2[feats].fillna(0), t2[col].clip(-15, 25), sample_weight=w2).predict(te[feats].fillna(0))
    if algo == 'ridge':
        from sklearn.linear_model import Ridge
        Xr, Xe = _xrank(tr, feats), _xrank(te, feats)
        yr = tr.groupby('date')[col].rank(pct=True).fillna(0.5)
        return Ridge(alpha=10.0).fit(Xr, yr, sample_weight=w).predict(Xe)
    raise ValueError(algo)


def day_rank(te, score):
    return pd.Series(score, index=te.index).groupby(te['date']).rank(pct=True).values


def predict(algo, tr, te, col, hl, cache=None):
    """Champion score. 'blend' = average within-day rank of the four base models (cache reuses component predictions)."""
    if algo != 'blend':
        return fit_predict(algo, tr, te, col, hl)
    parts = []
    for a in ('hgb', 'lgb_rank', 'rf', 'ridge'):
        s = cache.get(a) if cache is not None and a in cache else fit_predict(a, tr, te, col, hl)
        parts.append(day_rank(te, s))
    return np.mean(parts, axis=0)


def importance(tr, col, hl):
    """Which indicators drive the picks (LightGBM gain), for the report."""
    try:
        import lightgbm as lgb
        t2 = tr.sample(min(len(tr), 300000), random_state=3)
        m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        m.fit(t2[FEATS], t2[col].clip(-15, 25))
        g = pd.Series(m.booster_.feature_importance('gain'), index=FEATS)
        g = g / g.sum() * 100
        return [{'f': k, 'pct': round(float(v), 1)} for k, v in g.sort_values(ascending=False).head(10).items()]
    except Exception:
        return []


# ------------------------------------------------------------------ nightly training + scoring
def train_and_score(P, log, members=None, fold_len=250, nfolds=3):
    """Walk-forward on separate yearly windows (each model only sees data before its test year), per-index results,
    then refit the champion on everything and score the latest day."""
    from sklearn.isotonic import IsotonicRegression
    members = members or {}
    last = np.sort(P['date'].unique())[-1]
    res = {}
    for hz, cfg in CFG.items():
        t0 = time.time()
        H, k, col, algo = cfg['H'], cfg['k'], f'ret_{hz}', cfg.get('algo') or 'hgb'
        lab = P[P[col].notna()]
        ld = np.sort(lab['date'].unique())
        nf = max(1, min(nfolds, (len(ld) - 250) // fold_len))
        folds, preds, idx_nets = [], [], {ix: [] for ix in members}
        for f in range(nf, 0, -1):
            start, end = ld[-f * fold_len], (ld[-(f - 1) * fold_len] if f > 1 else ld[-1] + np.timedelta64(1, 'D'))
            tr = lab[lab['date'] < start - np.timedelta64(int(H * 1.6) + 2, 'D')]
            te = lab[(lab['date'] >= start) & (lab['date'] < end)]
            te = te.assign(pr=predict(algo, tr, te, col, cfg['hl']))
            te = te[tradable(te, hz)]
            preds.append(te[['date', 'pr', col]])
            top = te.sort_values('pr', ascending=False).groupby('date').head(k)
            net = top[col] - COST[hz]
            daily = net.groupby(top['date']).mean()
            folds.append({'from': str(pd.Timestamp(start).date()), 'to': str(pd.Timestamp(te['date'].max()).date()) if len(te) else '', 'net': round(float(net.mean()), 2) if len(net) else 0.0,
                          'win': round(float((net > 0).mean() * 100), 1) if len(net) else 0.0, 'base': round(float(te[col].mean() - COST[hz]), 2) if len(te) else 0.0,
                          'trades': int(len(top)), 'days': int(top['date'].nunique()),
                          'curve': [round(float(x), 1) for x in daily.cumsum().iloc[::max(1, len(daily) // 40)].tolist()]})
            for ix, mem in members.items():
                ti = te[te['s'].isin(mem)]
                tt = ti.sort_values('pr', ascending=False).groupby('date').head(k)
                if len(tt) >= 30:
                    idx_nets[ix].append((float((tt[col] - COST[hz]).mean()), float(((tt[col] - COST[hz]) > 0).mean() * 100), len(tt)))
        allp = pd.concat(preds)
        # Calibrate on the daily rank of the score, not the raw score: the final model is refit on all data and its raw
        # scores sit on a different scale from the fold models, which clipped every stock to the same chance/return.
        allp['rk'] = allp.groupby('date')['pr'].rank(pct=True)
        win_map = IsotonicRegression(out_of_bounds='clip', y_min=0.05, y_max=0.95).fit(allp['rk'], (allp[col] > COST[hz]).astype(float))
        ret_map = IsotonicRegression(out_of_bounds='clip').fit(allp['rk'], allp[col] - COST[hz])
        nets = [f_['net'] for f_ in folds]
        idx = {ix: {'net': round(np.mean([a for a, _, _ in v]), 2), 'min': round(min(a for a, _, _ in v), 2), 'win': round(np.mean([b for _, b, _ in v]), 1),
                    'edge': bool(min(a for a, _, _ in v) > 0), 'trades': int(sum(c for _, _, c in v))} for ix, v in idx_nets.items() if len(v) == len(folds)}
        oos = {'folds': folds, 'net': round(float(np.mean(nets)), 2), 'net_min': round(float(min(nets)), 2), 'k': k, 'H': H,
               'win': round(float(np.mean([f_['win'] for f_ in folds])), 1), 'edge': bool(min(nets) > 0),
               'from': folds[0]['from'], 'to': folds[-1]['to'], 'trades': int(sum(f_['trades'] for f_ in folds)),
               'rule': cfg['filter'], 'gap': cfg['gap'], 'geom': {x: cfg[x] for x in ('tm', 'sm', 'trm')}, 'hl': cfg['hl'],
               'algo': algo, 'algo_label': ALGO_LABEL.get(algo, algo), 'avoid': [{'k': a, 't': AVOID[a][0]} for a in cfg.get('avoid') or [] if a in AVOID],
               'idx': idx, 'cost': COST[hz]}
        cur = P[P['date'] == last].copy()
        cur['pr'] = predict(algo, lab, cur, col, cfg['hl'])
        tm = tradable(cur, hz)
        cur['rk'] = cur['pr'].rank(pct=True)
        if tm.any():  # rank among the stocks the backtest would have traded, as the calibration was fit that way
            cur.loc[tm, 'rk'] = cur.loc[tm, 'pr'].rank(pct=True)
        cur['p'] = win_map.predict(cur['rk'])
        cur['er'] = ret_map.predict(cur['rk'])
        T, S, TR = geo_pct(cfg, cur['atrp'].values)
        cur['T'], cur['S'], cur['TR'] = T, S, TR
        br = round(float(cur['breadth'].iloc[0] * 100), 1) if len(cur) else None
        oos['healthy_now'] = cfg['filter'] != 'breadth50' or (br or 0) > 50
        # rows that a rule would skip today regardless of the open (signal-time avoid conditions)
        sig_avoid = [a for a in cfg.get('avoid') or [] if a in AVOID and not a.startswith('gap')]
        cur['blocked'] = False
        for a in sig_avoid:
            cur['blocked'] |= np.asarray(AVOID[a][1](cur), bool)
        res[hz] = {'oos': oos, 'cur': cur, 'k': k, 'breadth': br}
        log(f'model {hz}: {algo} folds net {nets} %/trade (k={k}), breadth {br}% ({time.time() - t0:.0f}s)')
    return res


# ------------------------------------------------------------------ explanations
REASONS = [  # feature, condition, text
    ('d_hi20', lambda v: v >= -0.005, 'At or above its 20-day high (breakout)'),
    ('d_hi250', lambda v: v >= -0.05, 'Within 5% of its 52-week high'),
    ('vr1', lambda v: v >= math.log1p(1.8), 'Volume today {x}× the 20-day average'),
    ('vr5', lambda v: v >= math.log1p(1.4), 'Volume rising over the last 5 days'),
    ('rs126', lambda v: v >= 0.85, 'Stronger than {pct}% of NSE stocks over 6 months'),
    ('rs21', lambda v: v >= 0.85, 'Top {top}% performer over the last month'),
    ('st_dir', lambda v: v > 0, 'Supertrend is up'),
    ('adx', lambda v: v >= 25, 'Strong trend (ADX {adx})'),
    ('macd_h', lambda v: v > 0, 'MACD above its signal line (momentum building)'),
    ('bb_sq', lambda v: v <= 0.15, 'Bollinger squeeze: volatility is coiled, a big move often follows'),
    ('cmf', lambda v: v >= 0.15, 'Money flowing in (Chaikin flow {cmf})'),
    ('s50_s200', lambda v: v > 0, '50-day average above the 200-day (uptrend)'),
    ('rsi2', lambda v: v <= 15, 'Short-term oversold inside an uptrend (pullback entry)'),
    ('clv', lambda v: v >= 0.8, 'Closed near the day’s high (buyers in control)'),
    ('sec21', lambda v: v >= 0.05, 'Beating its sector by {sec}% this month'),
    ('nr7', lambda v: v >= 1, 'Narrowest range in 7 days (breakout setup)'),
]
RISKS = [
    ('rsi', lambda v: v >= 78, 'RSI {rsi}: overheated, sharp pullbacks are common'),
    ('atrp', lambda v: v >= 6, 'Very volatile: ~{atr}% a day'),
    ('c_s200', lambda v: v < 0, 'Still below its 200-day average'),
    ('gap', lambda v: v >= 0.04, 'Gapped up {gap}% today, so there’s a risk of chasing'),
    ('mkt_up', lambda v: v < 0.5, 'Nifty is below its 200-day average (weak market)'),
    ('vix', lambda v: v >= 20, 'India VIX {vix}: nervous market, bigger swings'),
    ('st_dir', lambda v: v < 0, 'Supertrend still down'),
]


def explain(row):
    why, risk = [], []
    fmt = dict(x=f'{math.expm1(row.get("vr1", 0) or 0):.1f}', pct=int((row.get('rs126') or 0) * 100), top=max(1, int((1 - (row.get('rs21') or 0)) * 100)),
               sec=f'{(row.get("sec21") or 0) * 100:.0f}', adx=f'{row.get("adx") or 0:.0f}', cmf=f'{row.get("cmf") or 0:.2f}',
               rsi=f'{row.get("rsi") or 0:.0f}', atr=f'{row.get("atrp") or 0:.1f}', gap=f'{(row.get("gap") or 0) * 100:.1f}', vix=f'{row.get("vix") or 0:.0f}')
    ok = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))
    for k, cond, txt in REASONS:
        v = row.get(k)
        if ok(v) and cond(v):
            why.append(txt.format(**fmt))
    for k, cond, txt in RISKS:
        v = row.get(k)
        if ok(v) and cond(v):
            risk.append(txt.format(**fmt))
    return why[:5], risk[:3]


def picks(res, names, series, sectors, nfl, members=None, max_per_sector=3):
    """Ranked list per horizon: the overall top 2k plus the top k inside every index, each row tagged with its indices."""
    members = {k: set(v) for k, v in (members or {}).items()}
    out = {}
    for hz, R in res.items():
        k, O = R['k'], R['oos']
        cfg = CFG[hz]
        cur = R['cur'].sort_values('pr', ascending=False).reset_index(drop=True)
        cur['ix'] = [[ix for ix, m in members.items() if s in m] for s in cur['s']]
        want = set(cur.index[:k * 3])
        for ix in members:
            want |= set(cur.index[cur['ix'].map(lambda L: ix in L)][:k * 2])
        rows = []
        for i in sorted(want):
            r = cur.loc[i]
            why, risk = explain(r.to_dict())
            if nfl.get(r['s'], 0) >= 3:
                risk.append(f'{nfl[r["s"]]} red flags in the fundamentals checklist')
            if series.get(r['s']) in ('BE', 'BZ'):
                risk.append(f'{series[r["s"]]} series: trade-to-trade, delivery only')
            base_ok = bool(O['healthy_now'] and r['er'] > 0 and not O.get('cool') and not r['blocked'] and not (hz == 'day' and series.get(r['s']) in ('BE', 'BZ')))
            rows.append({'rank': int(i) + 1, 's': r['s'], 'n': names.get(r['s'], r['s']), 'sec': r['sec'], 'ix': r['ix'], 'ok': base_ok,
                         'ser': series.get(r['s'], 'EQ'), 'px': round(float(r['px']), 2), 'p': round(float(r['p']) * 100), 'er': round(float(r['er']), 2),
                         'T': None if np.isnan(r['T']) else round(float(r['T']), 2), 'S': None if np.isnan(r['S']) else round(float(r['S']), 2),
                         'TR': None if np.isnan(r['TR']) else round(float(r['TR']), 2), 'gap': cfg['gap'], 'H': cfg['H'], 'blocked': bool(r['blocked']),
                         'atrp': round(float(r['atrp']), 2), 'rsi': round(float(r['rsi'])) if not np.isnan(r['rsi']) else None, 'tv': round(float(r['tv']), 1), 'why': why, 'risk': risk,
                         'r5': round(float(r['r5']) * 100, 1), 'r21': round(float(r['r21']) * 100, 1)})
        # overall top-k with a sector cap (avoid putting all eggs in one sector)
        per, top = {}, []
        for r in rows:
            sec = r['sec'] or 'Other'
            if per.get(sec, 0) >= max_per_sector and sec != 'Other':
                continue
            per[sec] = per.get(sec, 0) + 1
            top.append(r['s'])
            if len(top) >= k:
                break
        for r in rows:
            r['top'] = r['s'] in top
            r['act'] = bool(r['top'] and r['ok'] and O['edge'])
            r['grade'] = 'A' if r['act'] else 'B'
        out[hz] = rows
    return out
