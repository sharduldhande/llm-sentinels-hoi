"""Synthetic only. No network, no real data, no local LLM required."""
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import gemma_followups as f
from patient_memory_mimic4 import SYSTEM, atomic

def main():
    with tempfile.TemporaryDirectory() as temp:
        r=Path(temp); primary=r/'primary'; primary.mkdir(); histories=[]; gates=[]; labels=[]
        for i in range(10):
            h=dict(subject_id=i+1,hadm_id=i+100,patient_info='Age: 60; recorded gender: Unknown',days=[])
            for j in range(1,5):
                d=dict(hospital_day=j,cutoff=f'2150-01-{j:02d} 00:00:00',text=f'Hospital day {j} (observations available before this cutoff):\nWhite blood cell count: {j+5} K/uL\nGlucose: 90 mg/dL')
                h['days'].append(d); common=dict(hadm_id=i+100,subject_id=i+1,cutoff=d['cutoff']); eligible=int(not(i==0 and j==4));
                if eligible: gates.append(dict(**common,fold=i%5+1,cumulative=.8 if j==3 else .1))
                labels.append(dict(**common,hospital_day=j,hoi_next_24h=int(i in (2,4,6) and j==4),full_24h_followup=eligible))
            histories.append(h)
        hp=r/'histories.jsonl'; hp.write_text(''.join(json.dumps(h)+'\n' for h in histories));
        atomic(primary/'config.json',dict(backend='vllm',model='google/gemma-4-31B-it',url='http://127.0.0.1:8000',system=SYSTEM,history_sha256=f.sha(hp),limit_admissions=0,script_sha256=f.sha(Path(f.__file__).with_name('patient_memory_mimic4.py')),json_schema=True,seed=42,max_tokens=256))
        for m in ('today','window3','assessment','assessment_window3'):
            pp=primary/'restricted'/m; pp.mkdir(parents=True)
            for h in histories:
                rows=[dict(subject_id=h['subject_id'],hadm_id=h['hadm_id'],hospital_day=d['hospital_day'],cutoff=d['cutoff'],memory_model=m,llm_model='google/gemma-4-31B-it',status='ok',input_variant='original',repeat_index=1,infection_probability=.1,patient_memory='Mock prior assessment',prediction_input_tokens=100,prediction_output_tokens=20) for d in h['days']]
                atomic(pp/f"{h['hadm_id']}.json",rows)
        cart=r/'cart'; (cart/'restricted').mkdir(parents=True); pd.DataFrame(gates).to_csv(cart/'restricted/cart_predictions.csv',index=False); atomic(cart/'config.json',{'eligible_days':len(gates)}); atomic(cart/'restricted/tuning.json',[dict(model='cumulative',fold=i,gate_threshold=.5) for i in range(1,6)])
        target=r/'targets.csv'; pd.DataFrame(labels).to_csv(target,index=False)
        calls=[]
        def fake(a,p):
            calls.append(p); return dict(infection_probability=.8 if 'risk score: 1.0' in p else .01 if 'risk score: 0.0' in p else .1,patient_memory='Synthetic summary',prediction_input_tokens=110,prediction_output_tokens=20)
        for task in ('consistency','propagation','gate'):
            a=SimpleNamespace(task=task,primary=primary,cart=cart,targets=target,histories=hp,out=r/task,sample_seed=42,sample_admissions=10,limit_admissions=0,horizon=3,bootstrap=10)
            hs,cfg=f.prepare(a); (a.out/'restricted').mkdir(parents=True)
            for h in hs: f.run_one(a,h,fake)
            n=len(calls)
            for h in hs: f.run_one(a,h,fake)
            assert len(calls)==n, 'Resume should make no calls for complete checkpoints'
            d=f.collect(a,hs)
            if task=='gate':
                f.evaluate_gate(a,hs,d)
                assert len(d)==80
                g=d[d.policy.eq('periodic2')].sort_values(['hadm_id','hospital_day']); assert g.refresh.tolist()==[True,False,True,False]*10
                assert g.loc[~g.refresh,'prediction_input_tokens'].eq(0).all()
                assert pd.read_csv(a.out/'metrics.csv').n_days.eq(39).all()
                assert any('2 days ago' in p and 'Hospital day 2' in p and 'Hospital day 3' in p for p in calls)
            else:
                f.summarize(a,d); assert len(pd.read_csv(a.out/'metrics.csv'))>=6
                if task=='consistency': assert len(d)==60
                if task=='propagation': assert len(d)==90 and d.loc[(d.branch=='risk_high')&(d.step==1),'infection_probability'].eq(.8).all()
        print('PASS: synthetic consistency, propagation, fresh gate, matching, aggregation, and checkpoint resume. No live model tested.')
if __name__=='__main__': main()
