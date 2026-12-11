#!/usr/bin/env python3
"""Evaluate matched new prompt variants with labels kept outside inference."""
import argparse, os
from pathlib import Path
import pandas as pd
import numpy as np
from cart_mimic4 import keys, KEY, Y, F, S, rank, boot

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); p.add_argument('--pred',nargs=2,action='append',required=True,metavar=('NAME','CSV')); p.add_argument('--reference',default='today'); p.add_argument('--out',type=Path,required=True); p.add_argument('--bootstrap',type=int,default=2000); a=p.parse_args(); os.umask(0o077)
    if a.out.exists(): raise SystemExit('Choose a fresh output directory')
    t=keys(pd.read_csv(a.targets)); t=t[t[F].eq(1)|t[Y].eq(1)][KEY+['subject_id','hospital_day',Y]].copy(); d=t.copy(); cov=[]; names=[]
    for name,path in a.pred:
        if not name.isidentifier() or name in d: raise ValueError('Unique simple comparison names required')
        z=keys(pd.read_csv(path)); z=z[z.status.eq('ok')].copy(); z[S]=pd.to_numeric(z[S],errors='raise'); z['tokens']=z[['prediction_input_tokens','prediction_output_tokens']].apply(pd.to_numeric,errors='raise').sum(axis=1,min_count=2)
        if not z[S].between(0,1).all() or z.tokens.isna().any() or (z.tokens<0).any(): raise ValueError('Invalid score or tokens')
        m=t.merge(z[KEY+['subject_id','hospital_day',S,'tokens']],on=KEY,how='inner',suffixes=('','_pred'),validate='one_to_one');
        if not m.subject_id.eq(m.subject_id_pred).all() or not m.hospital_day.eq(m.hospital_day_pred).all(): raise ValueError('Prediction identity mismatch')
        cov.append(dict(model=name,scored_days=len(m),eligible_days=len(t),positives_scored=int(m[Y].sum()))); d=d.merge(m[KEY+[S,'tokens']].rename(columns={S:name,'tokens':name+'_tokens'}),on=KEY,how='inner',validate='one_to_one'); names.append(name)
    if d.empty or d[Y].nunique()!=2: raise ValueError('Matched sample lacks both outcome classes; finish full run before evaluation')
    if a.reference not in names: raise ValueError('Reference not supplied')
    d=d.sort_values(KEY).reset_index(drop=True); prev=d.groupby('hadm_id').hospital_day.shift(1); adjacent=(d.hospital_day-prev).eq(1); rows=[]; ref=rank(d[Y],d[a.reference]); cost=d[a.reference+'_tokens'].sum()
    for n in names:
        r=rank(d[Y],d[n]); delta=d.groupby('hadm_id')[n].diff().abs(); row=dict(model=n,n_days=len(d),positives=int(d[Y].sum()),prevalence=d[Y].mean(),**r,delta_auroc=r['auroc']-ref['auroc'],delta_ap=r['ap']-ref['ap'],mean_tokens=d[n+'_tokens'].mean(),token_savings=1-d[n+'_tokens'].sum()/cost,adjacent_pairs=int(adjacent.sum()),temporal_mae=delta[adjacent].mean())
        if n!=a.reference: row.update(boot(d,a.reference,n,a.bootstrap,42))
        rows.append(row)
    a.out.mkdir(parents=True); pd.DataFrame(rows).to_csv(a.out/'metrics.csv',index=False); pd.DataFrame(cov).to_csv(a.out/'coverage.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
