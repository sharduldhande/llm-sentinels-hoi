#!/usr/bin/env python3
"""MIMIC-IV follow-ups. Run only in an approved local environment; no external API.
Reuse primary checkpoints; never overwrite them. Labels used only in separate evaluation.
"""
import argparse, hashlib, json, math, os, random, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import numpy as np
import pandas as pd
from patient_memory_mimic4 import load, prompt, infer, request, atomic, SYSTEM
from cart_mimic4 import keys, KEY, Y, F, S, rank, boot

STOP=threading.Event()
CONS_MODES=('window3','assessment_window3')
VARIANTS=('identical','reformatted','duplicated')
BRANCHES=('control','risk_low','risk_high')
POLICIES=('periodic2','cart')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def stamp(): return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
def check_score(r):
    require(type(r[S]) in (int,float) and math.isfinite(r[S]) and 0<=r[S]<=1 and isinstance(r['patient_memory'],str) and 0<len(r['patient_memory'])<=600,'Invalid primary score or memory')
    require(all(type(r[k])==int and r[k]>0 for k in ('prediction_input_tokens','prediction_output_tokens')),'Missing primary token accounting')
def read_primary(a,h,mode):
    p=a.primary/'restricted'/mode/(str(h['hadm_id'])+'.json')
    rows=json.loads(p.read_text(encoding='utf-8'))
    require(len(rows)==len(h['days']),'Primary inference incomplete')
    for r,d in zip(rows,h['days']):
        require((r['subject_id'],r['hadm_id'],r['hospital_day'],r['cutoff'],r['memory_model'],r['llm_model'],r['status'],r['input_variant'],r['repeat_index'])==(h['subject_id'],h['hadm_id'],d['hospital_day'],d['cutoff'],mode,a.model,'ok','original',1),'Primary checkpoint mismatch')
        check_score(r)
    return rows

def prepare(a):
    cfg=json.loads((a.primary/'config.json').read_text(encoding='utf-8'))
    require(cfg['backend']=='vllm' and cfg['model']=='google/gemma-4-31B-it' and cfg['url']=='http://127.0.0.1:8000' and cfg['system']==SYSTEM and cfg['history_sha256']==sha(a.histories) and cfg['limit_admissions']==0,'Primary run settings or histories differ')
    require(cfg['script_sha256']==sha(Path(__file__).with_name('patient_memory_mimic4.py')),'Original inference script differs from the primary run')
    require(type(cfg['json_schema']) is bool,'Invalid primary JSON-schema setting')
    a.model=cfg['model']; a.backend='vllm'; a.url=cfg['url']; a.seed=cfg['seed']; a.max_tokens=cfg['max_tokens']; a.json_schema=cfg['json_schema']
    histories=load(a.histories)
    # Label-blind sampling: one randomly selected cutoff per admission, after day 1.
    rng=random.Random(a.sample_seed); hs=sorted(histories,key=lambda h:h['hadm_id'])
    if a.task in ('consistency','propagation'):
        hs=[h for h in hs if len(h['days'])>=2]; rng.shuffle(hs); hs=hs[:a.sample_admissions]
        anchors={h['hadm_id']:rng.randrange(1,len(h['days'])) if a.task=='consistency' else rng.randrange(1,max(2,len(h['days'])-a.horizon+1)) for h in hs}
    else:
        anchors={}; hs=hs[:a.limit_admissions] if a.limit_admissions else hs
    require(bool(hs),'No selected admissions')
    a.anchors=anchors
    modes=CONS_MODES if a.task=='consistency' else ('assessment',) if a.task=='propagation' else ('assessment','today')
    # Verify every selected primary checkpoint and hash its contents without exporting it.
    manifest=hashlib.sha256()
    for h in hs:
        for m in modes:
            r=read_primary(a,h,m); manifest.update(digest(r).encode())
    cfg_record=dict(task=a.task,history_sha256=cfg['history_sha256'],primary_config_sha256=sha(a.primary/'config.json'),primary_selected_sha256=manifest.hexdigest(),script_sha256=sha(__file__),model=a.model,seed=a.seed,max_tokens=a.max_tokens,sample_seed=a.sample_seed,sample_admissions=a.sample_admissions if a.task!='gate' else None,horizon=a.horizon if a.task=='propagation' else None,limit_admissions=a.limit_admissions if a.task=='gate' else None,selected_admissions=len(hs),selected_days=sum(len(h['days']) for h in hs),selection_sha256=digest([(h['hadm_id'],anchors.get(h['hadm_id'])) for h in hs]))
    if a.task=='gate':
        a.gates=load_gates(a, histories)
        cfg_record.update(cart_predictions_sha256=sha(a.cart/'restricted/cart_predictions.csv'),cart_tuning_sha256=sha(a.cart/'restricted/tuning.json'),policy='cumulative CART risk >= fold median inner-OOF threshold OR >=3 days since refresh; periodic2 refresh every 2 days; first/missing gate refresh; collect every unseen daily block')
    return hs,cfg_record

def load_gates(a,histories):
    # Explicit column allowlist. Never read outcome or follow-up columns for generation.
    c=keys(pd.read_csv(a.cart/'restricted/cart_predictions.csv',usecols=['hadm_id','cutoff','subject_id','fold','cumulative']))
    cfg=json.loads((a.cart/'config.json').read_text()); require(len(c)==cfg['eligible_days'],'CART coverage differs from config')
    tuning=json.loads((a.cart/'restricted/tuning.json').read_text()); t=[r for r in tuning if r['model']=='cumulative']; th={int(r['fold']):float(r['gate_threshold']) for r in t}
    require(len(t)==5 and set(th)==set(range(1,6)) and all(0<=x<=1 for x in th.values()),'Invalid CART thresholds')
    require(c.cumulative.between(0,1).all() and c.fold.isin(th).all() and c.groupby('subject_id').fold.nunique().eq(1).all(),'Invalid CART score/fold')
    hist={(h['hadm_id'],pd.Timestamp(d['cutoff'])):(h['subject_id'],i,len(h['days'])) for h in histories for i,d in enumerate(h['days'])}
    gates={}
    for r in c.itertuples(index=False):
        k=(r.hadm_id,r.cutoff); require(k in hist and hist[k][0]==r.subject_id,'CART history identity mismatch'); gates[k]=(float(r.cumulative),th[int(r.fold)])
    missing=[k for k in hist if k not in gates]
    require(all(hist[k][1]==hist[k][2]-1 for k in missing),'CART missing nonterminal day; refusing policy run')
    return gates

def call(a,content,infer_fn):
    if STOP.is_set(): raise InterruptedError('Interrupted')
    t=time.monotonic(); v=infer_fn(a,content); return {**v,'prediction_seconds':time.monotonic()-t}

def variant_prompt(h,i,mode,previous,variant):
    base=prompt(h,i,mode,previous)
    if variant=='identical': return base
    current=h['days'][i]['text']; require(base.endswith(current),'Unexpected prompt structure')
    prefix=base[:-len(current)]
    if variant=='reformatted': return prefix+current.replace('\n','\n\n')
    # Duplicate a measured line; if none, duplicate the existing missingness statement.
    lines=current.splitlines(); require(len(lines)>=2,'Daily text missing observation lines')
    return base+'\n'+lines[1]

def do_consistency(a,h,state,save,infer_fn):
    i=a.anchors[h['hadm_id']]
    for m in CONS_MODES:
        rows=read_primary(a,h,m); prev=rows[i-1]; base=rows[i][S]
        for variant in VARIANTS:
            k=f'{m}:{variant}'
            if k in state: continue
            v=call(a,variant_prompt(h,i,m,prev,variant),infer_fn)
            state[k]={'mode':m,'variant':variant,'hospital_day':i+1,'saved_score':base,**v}; save()

def do_propagation(a,h,state,save,infer_fn):
    i=a.anchors[h['hadm_id']]; rows=read_primary(a,h,'assessment'); steps=min(a.horizon,len(rows)-i)
    for branch in BRANCHES:
        previous=dict(rows[i-1]);
        # One-time numeric intervention only; identical prior assessment text.
        if branch=='risk_low': previous[S]=0.0
        elif branch=='risk_high': previous[S]=1.0
        initial=previous[S]
        for j in range(steps):
            k=f'{branch}:{j}'
            if k not in state:
                v=call(a,prompt(h,i+j,'assessment',previous),infer_fn)
                state[k]={'branch':branch,'step':j+1,'hospital_day':i+j+1,'injected_prior_score':initial,'original_prior_score':rows[i-1][S],'saved_score':rows[i+j][S],**v}; save()
            previous=state[k]

def gate_prompt(h,i,last_i,prev):
    if last_i is None: return prompt(h,i,'assessment',None)
    # Same daily-assessment prompt when no days skipped. If skipped, supply *all*
    # daily observation blocks since last inference, without fabricating assessments.
    base=prompt(h,i,'assessment',prev)
    current=h['days'][i]['text']; require(base.endswith(current),'Unexpected prompt structure')
    prefix=base[:-len(current)]
    if i-last_i>1:
        prefix=prefix.replace('Previous cutoff model risk score:',f'Last model risk score (hospital day {last_i+1}, {i-last_i} days ago):',1)
    return prefix+'\n\n'.join(d['text'] for d in h['days'][last_i+1:i+1])

def do_gate(a,h,state,save,infer_fn):
    for policy in POLICIES:
        previous=None; last_i=None
        for i,d in enumerate(h['days']):
            k=f'{policy}:{i}'; g=a.gates.get((h['hadm_id'],pd.Timestamp(d['cutoff'])))
            refresh=last_i is None or (policy=='periodic2' and i-last_i>=2) or (policy=='cart' and (g is None or i-last_i>=3 or g[0]>=g[1]))
            if k in state:
                require(state[k]['refresh']==refresh,'Checkpoint refresh mismatch')
                v=state[k]
            else:
                if STOP.is_set(): raise InterruptedError('Interrupted')
                if refresh: v=call(a,gate_prompt(h,i,last_i,previous),infer_fn)
                else: v={S:previous[S],'prediction_input_tokens':0,'prediction_output_tokens':0,'prediction_seconds':0.0}
                v={**v,'policy':policy,'hospital_day':i+1,'cutoff':d['cutoff'],'refresh':refresh,'days_since_refresh':0 if refresh else i-last_i,'gate_missing':g is None}; state[k]=v; save()
            if refresh: previous=v; last_i=i

def run_one(a,h,infer_fn=infer):
    path=a.out/'restricted'/f"{h['hadm_id']}.json"
    state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    before=len(state)
    def save(): atomic(path,state)
    {'consistency':do_consistency,'propagation':do_propagation,'gate':do_gate}[a.task](a,h,state,save,infer_fn)
    new=[v for v in list(state.values())[before:]]
    return len(state),sum(v.get('refresh',True) for v in state.values()),sum(v.get('refresh',True) for v in new)

def collect(a,hs):
    rows=[]
    for h in hs:
        p=a.out/'restricted'/f"{h['hadm_id']}.json"; require(p.exists(),'Incomplete follow-up run')
        state=json.loads(p.read_text(encoding='utf-8'))
        expected=6 if a.task=='consistency' else 3*min(a.horizon,len(h['days'])-a.anchors[h['hadm_id']]) if a.task=='propagation' else 2*len(h['days'])
        require(len(state)==expected,'Incomplete admission checkpoint')
        rows.extend(dict(subject_id=h['subject_id'],hadm_id=h['hadm_id'],**v) for v in state.values())
    return pd.DataFrame(rows)

def mean_ci(d,col,seed=42,n=2000):
    g=d.groupby('subject_id')[col].agg(['sum','count']); s=g['sum'].to_numpy(); c=g['count'].to_numpy(); rng=np.random.default_rng(seed); out=[]
    for _ in range(n):
        ix=rng.integers(0,len(g),len(g)); out.append(s[ix].sum()/c[ix].sum())
    return np.quantile(out,[.025,.975]) if n else [np.nan,np.nan]

def summarize(a,d):
    results=[]
    if a.task=='consistency':
        d['abs_change']=(d[S]-d.saved_score).abs(); k=['subject_id','hadm_id','hospital_day','mode']; q=d.pivot(index=k,columns='variant',values='abs_change').reset_index()
        for m,g in q.groupby('mode'):
            for variant in VARIANTS:
                z=g.copy(); z['excess']=z[variant]-z.identical; lo,hi=mean_ci(z,'excess',n=a.bootstrap)
                results.append(dict(mode=m,variant=variant,n=len(z),mae=z[variant].mean(),identical_mae=z.identical.mean(),excess_mae=z.excess.mean(),excess_low=lo,excess_high=hi))
        # Direct difference of excess sensitivity under identical observation windows.
        for variant in ('reformatted','duplicated'):
            q['excess']=q[variant]-q.identical; z=q.pivot(index=k[:-1],columns='mode',values='excess').reset_index(); z['contrast']=z.assessment_window3-z.window3; lo,hi=mean_ci(z,'contrast',n=a.bootstrap)
            results.append(dict(mode='memory_minus_window',variant=variant,n=len(z),excess_mae=z.contrast.mean(),excess_low=lo,excess_high=hi))
    else:
        q=d.pivot(index=['subject_id','hadm_id','step'],columns='branch',values=S).reset_index()
        saved=d[d.branch.eq('control')][['subject_id','hadm_id','step','saved_score']]
        q=q.merge(saved,on=['subject_id','hadm_id','step'],validate='one_to_one')
        for step,g in q.groupby('step'):
            for branch in ('risk_low','risk_high'):
                z=g.copy(); z['signed']=z[branch]-z.control; z['abs']=z.signed.abs(); lo,hi=mean_ci(z,'signed',n=a.bootstrap); alo,ahi=mean_ci(z,'abs',n=a.bootstrap)
                results.append(dict(step=step,branch=branch,n=len(z),signed_change=z.signed.mean(),signed_low=lo,signed_high=hi,mae=z['abs'].mean(),mae_low=alo,mae_high=ahi,control_vs_saved_mae=(z.control-z.saved_score).abs().mean()))
    pd.DataFrame(results).to_csv(a.out/'metrics.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))

def evaluate_gate(a,hs,d):
    # Labels are opened ONLY here, after all sequential predictions are committed.
    t=keys(pd.read_csv(a.targets,usecols=KEY+['subject_id','hospital_day',Y,F])); t=t[t[F].eq(1)|t[Y].eq(1)].copy(); t=t[t.hadm_id.isin([h['hadm_id'] for h in hs])]
    require(t[Y].isin([0,1]).all(),'Invalid evaluation labels')
    refs=[]
    for h in hs:
        for mode in ('assessment','today'):
            for r in read_primary(a,h,mode): refs.append(dict(subject_id=r['subject_id'],hadm_id=r['hadm_id'],cutoff=r['cutoff'],hospital_day=r['hospital_day'],policy='daily_'+mode,refresh=True,**{S:r[S],'prediction_input_tokens':r['prediction_input_tokens'],'prediction_output_tokens':r['prediction_output_tokens']}))
    allpred=pd.concat([d,pd.DataFrame(refs)],ignore_index=True); allpred['tokens']=allpred.prediction_input_tokens+allpred.prediction_output_tokens
    names=['daily_assessment','daily_today',*POLICIES]; wide=t.copy(); cov=[]; matched={}
    for name in names:
        z=keys(allpred[allpred.policy.eq(name)]); m=t.merge(z[KEY+['subject_id','hospital_day',S,'tokens','refresh']],on=KEY,how='inner',suffixes=('','_pred'),validate='one_to_one'); require(m.subject_id.eq(m.subject_id_pred).all() and m.hospital_day.eq(m.hospital_day_pred).all(),'Gate evaluation identity mismatch'); require(len(m)==len(t),'Gate coverage mismatch')
        cov.append(dict(model=name,eligible_days=len(t),scored_days=len(m),positives_scored=int(m[Y].sum())))
        matched[name]=m; wide=wide.merge(m[KEY+[S,'tokens','refresh']].rename(columns={S:name,'tokens':name+'_tokens','refresh':name+'_refresh'}),on=KEY,validate='one_to_one')
    wide=wide.sort_values(KEY).reset_index(drop=True); pd.DataFrame(cov).to_csv(a.out/'coverage.csv',index=False)
    if wide[Y].nunique()!=2:
        print('Both classes not present; coverage saved, ranking metrics omitted.'); return
    ref=rank(wide[Y],wide.daily_assessment); ref_tokens=wide.daily_assessment_tokens.sum(); full_ref=allpred[allpred.policy.eq('daily_assessment')]; rows=[]
    # 20% screening budget, fractional expected recall for tied boundary scores.
    def budget_recall(y,s):
        k=max(1,int(np.ceil(.2*len(y)))); thresh=np.sort(s.to_numpy())[-k]; above=s>thresh; tie=s==thresh; frac=(k-int(above.sum()))/int(tie.sum()); return float((y[above].sum()+frac*y[tie].sum())/y.sum())
    def alert_lead(name):
        leads=[]
        for _,g in wide.groupby('hadm_id',sort=False):
            positives=g[g[Y].eq(1)]
            if positives.empty: continue
            end=int(positives.hospital_day.iloc[0]); recent=g[g.hospital_day.between(end-2,end)]
            hits=recent[recent[name]>=.05]
            if not hits.empty: leads.append(end-int(hits.hospital_day.min()))
        return len(leads),float(np.mean(leads)) if leads else np.nan
    for name in names:
        v=rank(wide[Y],wide[name]); m=allpred[allpred.policy.eq(name)]; alerts=wide[name]>=.05; pos=wide[Y].eq(1); base_alert=wide.daily_assessment>=.05
        row=dict(model=name,n_days=len(wide),positives=int(pos.sum()),prevalence=wide[Y].mean(),**v,delta_auroc=v['auroc']-ref['auroc'],delta_ap=v['ap']-ref['ap'],eligible_refresh_calls=int(wide[name+'_refresh'].sum()),eligible_call_savings=1-wide[name+'_refresh'].mean(),eligible_tokens=int(wide[name+'_tokens'].sum()),eligible_token_savings=1-wide[name+'_tokens'].sum()/ref_tokens,all_attempted_days=len(m),all_refresh_calls=int(m.refresh.sum()),all_tokens=int(m.tokens.sum()),all_token_savings=1-m.tokens.sum()/full_ref.tokens.sum(),recall_top20_budget=budget_recall(wide[Y],wide[name]),recall_at_005=alerts[pos].mean(),alert_fraction_at_005=alerts.mean(),positive_days_missed_vs_daily=int((pos&base_alert&~alerts).sum()),positive_days_gained_vs_daily=int((pos&~base_alert&alerts).sum()))
        detected,lead=alert_lead(name); row.update(positive_admissions_alerted_last3=detected,mean_alert_lead_days_before_positive_cutoff=lead)
        if name!='daily_assessment': row.update(boot(wide,'daily_assessment',name,a.bootstrap,42))
        rows.append(row)
    pd.DataFrame(rows).to_csv(a.out/'metrics.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('task',choices=['consistency','propagation','gate']); p.add_argument('--histories',type=Path,default=Path('patient_histories/patient_histories.jsonl')); p.add_argument('--primary',type=Path,default=Path('patient_memory_gemma')); p.add_argument('--cart',type=Path,default=Path('evaluation_cart_extension')); p.add_argument('--targets',type=Path,default=Path('patient_histories/prediction_targets.csv')); p.add_argument('--out',type=Path,required=True); p.add_argument('--sample-admissions',type=int,default=100); p.add_argument('--sample-seed',type=int,default=42); p.add_argument('--horizon',type=int,default=3); p.add_argument('--limit-admissions',type=int,default=0); p.add_argument('--workers',type=int,default=4); p.add_argument('--timeout',type=int,default=180); p.add_argument('--bootstrap',type=int,default=2000); p.add_argument('--evaluate-only',action='store_true'); p.add_argument('--confirm-local-services',action='store_true'); a=p.parse_args(); os.umask(0o077)
    require(a.confirm_local_services,'Confirm approved local services, no cloud/telemetry'); require(a.workers>0 and a.sample_admissions>0 and a.horizon>=1 and a.limit_admissions>=0 and a.bootstrap>=0 and a.timeout>0,'Invalid limits')
    hs,cfg=prepare(a); a.out.mkdir(parents=True,exist_ok=True); cp=a.out/'config.json'
    if cp.exists(): require(json.loads(cp.read_text())==cfg,'Configuration changed; use fresh output directory')
    else:
        require(not a.evaluate_only and not any(a.out.iterdir()),'Expected new inference output folder'); atomic(cp,cfg)
    (a.out/'restricted').mkdir(exist_ok=True)
    if not a.evaluate_only:
        models=request(a.url,'/v1/models',None,a.timeout); require(a.model in [m.get('id') for m in models.get('data',[])],'Gemma not listed on local vLLM server')
        # Exclusive process lock, portable on Windows/Linux; stale lock can be removed only after verifying no process remains.
        lock=a.out/'RUNNING.lock'; fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.write(fd,str(os.getpid()).encode()); os.close(fd)
        started=time.monotonic(); done=total=calls=0; pool=ThreadPoolExecutor(max_workers=a.workers)
        try:
            futures=[pool.submit(run_one,a,h) for h in hs]
            for f in as_completed(futures):
                n,c,new=f.result(); done+=1; total+=n; calls+=new
                if done%10==0 or done==len(hs):
                    dt=max(.001,time.monotonic()-started); print(f'[{stamp()}] {a.task}: admissions {done}/{len(hs)} | committed rows {total} | new calls {calls} | {calls/dt:.2f} new calls/s | elapsed {dt:.0f}s',flush=True)
        finally:
            STOP.set(); pool.shutdown(wait=True,cancel_futures=True); lock.unlink(missing_ok=True)
    d=collect(a,hs)
    if a.task=='gate': evaluate_gate(a,hs,d)
    else: summarize(a,d)
    print(f'[{stamp()}] Finished {a.task}. Only aggregate outputs outside restricted/.',flush=True)
if __name__=='__main__': main()
