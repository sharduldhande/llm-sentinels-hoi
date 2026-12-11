#!/usr/bin/env python3
"""Sequential, admission-isolated patient assessment memory. Local inference only.
No labels read during generation. Keep checkpoint and predictions private.
"""
import argparse, csv, hashlib, json, math, os, time
from datetime import datetime,timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.parse import urlsplit
from urllib.error import HTTPError

MODES=('today','window3','prior_score','assessment','assessment_window3')
SYSTEM=('You are a research prediction model. Use only observations available before the current cutoff. Estimate the probability of a first culture-confirmed hospital-onset infection beginning in the next 24 hours, assuming the patient is currently at risk. Missing laboratory measurements are unknown, not normal or zero. Any prior assessment is an uncertain model output, not a confirmed diagnosis; correct it when new evidence contradicts it. Do not invent measurements or diagnoses. Return only JSON with infection_probability (number 0 to 1) and patient_memory (a brief factual summary of relevant observed trends, uncertainties, and prior assessment, maximum 600 characters). Do not include identifiers.')
SCHEMA={'type':'object','properties':{'infection_probability':{'type':'number','minimum':0,'maximum':1},'patient_memory':{'type':'string','maxLength':600}},'required':['infection_probability','patient_memory'],'additionalProperties':False}
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): raise RuntimeError('Redirect forbidden')

def request(url,path,payload,timeout):
    try:
        opener=build_opener(ProxyHandler({}),NoRedirect()); req=Request(url+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'}); 
        with opener.open(req,timeout=timeout) as r: return json.load(r)
    except HTTPError as e: raise RuntimeError(f'Local inference HTTP {e.code}; no response body logged') from None
    except Exception: raise RuntimeError('Local inference request failed; no patient text logged') from None

def load(path):
    seen=set(); result=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            h=json.loads(line); hid=int(h['hadm_id']); assert hid not in seen and h['days'] and isinstance(h['patient_info'],str); seen.add(hid); prev=None
            for i,d in enumerate(h['days'],1):
                t=datetime.fromisoformat(d['cutoff']); assert t==t.replace(hour=0,minute=0,second=0,microsecond=0) and int(d['hospital_day'])==i and isinstance(d['text'],str) and d['text'].strip(); assert prev is None or t-prev==timedelta(days=1); prev=t
            result.append(h)
    return result

def prompt(h,i,mode,previous):
    days=h['days']; recent=days[max(0,i-2):i+1] if mode in ('window3','assessment_window3') else days[i:i+1]
    mem='No prior assessment supplied.'
    if previous is not None and mode in ('prior_score','assessment','assessment_window3'):
        mem='Previous cutoff model risk score: '+str(previous['infection_probability'])+' (uncertain; prior 24-hour forecast, not a current probability).'
        if mode!='prior_score': mem+='\nPrevious model assessment: '+previous['patient_memory']
    return h['patient_info']+'\n\n'+mem+'\n\nObservations available at the current cutoff:\n'+'\n\n'.join(d['text'] for d in recent)

def infer(a,content):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
    if a.backend=='ollama':
        r=request(a.url,'/api/chat',{'model':a.model,'messages':messages,'stream':False,'format':SCHEMA,'options':{'temperature':0,'seed':a.seed,'num_ctx':8192,'num_predict':a.max_tokens}},a.timeout); text=r['message']['content']; tin=r.get('prompt_eval_count'); tout=r.get('eval_count')
    else:
        payload={'model':a.model,'messages':messages,'temperature':0,'seed':a.seed,'max_tokens':a.max_tokens,'stream':False}
        if a.json_schema: payload['response_format']={'type':'json_schema','json_schema':{'name':'assessment','schema':SCHEMA,'strict':True}}
        r=request(a.url,'/v1/chat/completions',payload,a.timeout); text=r['choices'][0]['message']['content']; usage=r.get('usage',{}); tin=usage.get('prompt_tokens'); tout=usage.get('completion_tokens')
    try:
        obj=json.loads(text); p=obj['infection_probability']; mem=obj['patient_memory']; assert type(p) in (int,float) and math.isfinite(p) and 0<=p<=1 and isinstance(mem,str) and 0<len(mem)<=600
        assert type(tin)==int and type(tout)==int and tin>0 and tout>0
        return dict(infection_probability=float(p),patient_memory=mem,prediction_input_tokens=tin,prediction_output_tokens=tout)
    except (ValueError,KeyError,AssertionError,TypeError): raise RuntimeError('Invalid JSON, memory length, score or token accounting; no output text logged') from None

def atomic(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def process(a,h,mode,infer_fn=infer):
    path=a.out/'restricted'/mode/(str(h['hadm_id'])+'.json'); rows=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if len(rows)>len(h['days']): raise ValueError('Checkpoint longer than history')
    for row,d in zip(rows,h['days']):
        if (row['hadm_id'],row['subject_id'],row['cutoff'],row['hospital_day'],row['memory_model'])!=(h['hadm_id'],h['subject_id'],d['cutoff'],d['hospital_day'],mode): raise ValueError('Checkpoint mismatch')
    for i in range(len(rows),len(h['days'])):
        d=h['days'][i]; previous=rows[-1] if rows else None; content=prompt(h,i,mode,previous); start=time.monotonic()
        # Stop rather than silently propagate a failed or fabricated assessment. Re-run same command to resume.
        v=infer_fn(a,content); rows.append(dict(subject_id=h['subject_id'],hadm_id=h['hadm_id'],cutoff=d['cutoff'],hospital_day=d['hospital_day'],memory_model=mode,input_variant='original',repeat_index=1,status='ok',llm_model=a.model,prediction_seconds=time.monotonic()-start,**v)); atomic(path,rows)
    return len(rows)

def export(a,histories,mode):
    path=a.out/'restricted'/f'{mode}_predictions.csv'; tmp=path.with_suffix('.tmp')
    fields=['subject_id','hadm_id','cutoff','hospital_day','memory_model','input_variant','repeat_index','status','llm_model','infection_probability','prediction_input_tokens','prediction_output_tokens','prediction_seconds']
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for h in histories:
            q=a.out/'restricted'/mode/(str(h['hadm_id'])+'.json')
            if not q.exists(): continue
            w.writerows(json.loads(q.read_text(encoding='utf-8')))
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--histories',type=Path,default=Path('patient_histories/patient_histories.jsonl')); p.add_argument('--out',type=Path,required=True); p.add_argument('--backend',choices=['ollama','vllm'],required=True); p.add_argument('--url',required=True); p.add_argument('--model',required=True); p.add_argument('--modes',nargs='+',choices=MODES,default=['today','window3','assessment','assessment_window3','prior_score']); p.add_argument('--workers',type=int,default=4); p.add_argument('--limit-admissions',type=int,default=0); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-tokens',type=int,default=256); p.add_argument('--timeout',type=int,default=180); p.add_argument('--json-schema',action='store_true'); p.add_argument('--confirm-local-services',action='store_true'); a=p.parse_args(); os.umask(0o077)
    u=urlsplit(a.url); a.url=a.url.rstrip('/');
    if not a.confirm_local_services or u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.username or u.password or u.path not in ('','/') or u.query or u.fragment: p.error('Confirm approved local inference and use loopback HTTP URL only.')
    if a.backend=='ollama' and ('cloud' in a.model.lower() or '@' in a.model): p.error('Use a locally installed model; disable Ollama cloud access.')
    if a.workers<1 or a.limit_admissions<0 or a.max_tokens<1: p.error('Invalid limits')
    # Verify model is present on the local server, never trigger automatic model download.
    models=request(a.url,'/api/tags' if a.backend=='ollama' else '/v1/models',None,a.timeout); ids=[m.get('name',m.get('model')) for m in models.get('models',[])] if a.backend=='ollama' else [m['id'] for m in models['data']]
    if a.model not in ids: raise SystemExit('Requested model not listed on local server; verify local model name.')
    histories=load(a.histories); histories=histories[:a.limit_admissions] if a.limit_admissions else histories
    config={'history_sha256':hashlib.sha256(a.histories.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'backend':a.backend,'url':a.url,'model':a.model,'modes':a.modes,'seed':a.seed,'max_tokens':a.max_tokens,'json_schema':a.json_schema,'limit_admissions':a.limit_admissions,'system':SYSTEM}
    a.out.mkdir(parents=True,exist_ok=True); cp=a.out/'config.json'
    if cp.exists():
        if json.loads(cp.read_text())!=config: raise SystemExit('Configuration differs. Choose a fresh output directory.')
    elif any(a.out.iterdir()): raise SystemExit('Output folder not empty')
    else: atomic(cp,config)
    for mode in a.modes:
        (a.out/'restricted'/mode).mkdir(parents=True,exist_ok=True); done=0
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                for n in pool.map(lambda h:process(a,h,mode),histories):
                    done+=n
                    if done%100<n: print(f'{mode}: {done} patient-days committed',flush=True)
        finally: export(a,histories,mode)
        print(f'{mode}: {done} days complete',flush=True)
if __name__=='__main__': main()
