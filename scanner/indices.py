"""NSE index constituents (official niftyindices.com lists), cached in data/indices.json and refreshed weekly."""
import io, json, os, time
import pandas as pd

INDICES = {  # key: (label, file)
    'nifty50': ('Nifty 50', 'ind_nifty50list.csv'),
    'next50': ('Next 50', 'ind_niftynext50list.csv'),
    'nifty500': ('Nifty 500', 'ind_nifty500list.csv'),
    'midcap150': ('Midcap 150', 'ind_niftymidcap150list.csv'),
    'smallcap250': ('Smallcap 250', 'ind_niftysmallcap250list.csv'),
    'bank': ('Bank', 'ind_niftybanklist.csv'),
    'it': ('IT', 'ind_niftyitlist.csv'),
    'auto': ('Auto', 'ind_niftyautolist.csv'),
    'pharma': ('Pharma', 'ind_niftypharmalist.csv'),
    'metal': ('Metal', 'ind_niftymetallist.csv'),
    'fmcg': ('FMCG', 'ind_niftyfmcglist.csv'),
    'energy': ('Energy', 'ind_niftyenergylist.csv'),
    'psubank': ('PSU Bank', 'ind_niftypsubanklist.csv'),
    'realty': ('Realty', 'ind_niftyrealtylist.csv'),
    'finserv': ('Fin Services', 'ind_niftyfinancelist.csv'),
}


def load(data_dir, http, log, demo=False, universe=None):
    path = os.path.join(data_dir, 'indices.json')
    try:
        old = json.load(open(path))
    except Exception:
        old = {}
    if demo:
        syms = [u['s'] for u in (universe or [])]
        return {'labels': {k: v[0] for k, v in INDICES.items()}, 'members': {k: syms[i % 3::3][:50] for i, k in enumerate(INDICES)}}
    if old.get('t', 0) > time.time() - 6 * 86400 and len(old.get('members', {})) >= 10:
        return old
    members = dict(old.get('members', {}))
    for k, (label, f) in INDICES.items():
        try:
            r = http('https://niftyindices.com/IndexConstituent/' + f)
            df = pd.read_csv(io.StringIO(getattr(r, 'text', r)))
            col = next(c for c in df.columns if c.strip().lower() == 'symbol')
            syms = sorted(df[col].astype(str).str.strip().tolist())
            if len(syms) >= 10:
                members[k] = syms
        except Exception as e:
            log('WARN index', k, e)
    out = {'t': time.time(), 'labels': {k: v[0] for k, v in INDICES.items()}, 'members': members}
    if len(members) >= 5:
        json.dump(out, open(path, 'w'))
    log(f'indices: {len(members)} lists')
    return out
