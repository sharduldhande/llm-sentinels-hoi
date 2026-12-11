"""Synthetic smoke tests only; no MIMIC data or live inference server."""
import tempfile, subprocess, sys, json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import numpy as np
from cart_mimic4 import LABS, Y, F, S, KEY
from patient_memory_mimic4 import process, export, prompt

def main():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); inp=root/'input'; inp.mkdir(); rows=[]; rng=np.random.default_rng(42)
        for i in range(60):
            for j in range(1,5):
                rows.append(dict(subject_id=i+1,hadm_id=i+101,cutoff=f'2150-01-{j:02} 00:00:00',hospital_day=j,age=60+i%15,gender='F' if i%2 else 'M',**{c:float(rng.normal(10,2)) if (i+j)%7 else np.nan for c in LABS},**{Y:int(i%3==0 and j==4),F:1},fold=i%5+1))
        d=pd.DataFrame(rows); d.drop(columns=[Y,F,'fold']).to_csv(inp/'patient_daily.csv',index=False); d[KEY+[Y,F,'subject_id','hospital_day']].to_csv(inp/'infection_labels.csv',index=False); d[KEY+['subject_id','hospital_day',Y,F,'fold']].to_csv(root/'fold.csv',index=False)
        pred=d[KEY+['subject_id','hospital_day']].copy(); pred['memory_model']='full_history'; pred['input_variant']='original'; pred['repeat_index']=1; pred['status']='ok'; pred[S]=rng.random(len(d)); pred['prediction_input_tokens']=100; pred['prediction_output_tokens']=20; pred.to_csv(root/'saved.csv',index=False)
        here=Path(__file__).resolve().parent
        subprocess.run([sys.executable,str(here/'cart_mimic4.py'),'--input-dir',str(inp),'--folds',str(root/'fold.csv'),'--out',str(root/'cart'),'--llm','llama',str(root/'saved.csv'),'--bootstrap','10'],check=True,capture_output=True)
        m=pd.read_csv(root/'cart/metrics.csv'); assert len(m)==10 and m.n_days.eq(len(d)).all(); assert m.loc[m.model=='llama_daily','call_savings'].iloc[0]==0
        histories=[]
        for hid,g in d.groupby('hadm_id'):
            histories.append(dict(hadm_id=int(hid),subject_id=int(g.subject_id.iloc[0]),patient_info='Age: 60; gender: unknown',days=[dict(cutoff=r.cutoff,hospital_day=r.hospital_day,text=f'Day {r.hospital_day}: WBC {r.hospital_day+5}') for r in g.itertuples()]))
        a=SimpleNamespace(out=root/'memory',model='synthetic'); calls=[]
        def fake(a,content):
            calls.append(content); return {S:.02,'patient_memory':'Mock assessment','prediction_input_tokens':100,'prediction_output_tokens':20}
        for mode in ['today','assessment']:
            (a.out/'restricted'/mode).mkdir(parents=True)
            for h in histories:
                process(a,h,mode,fake)
            export(a,histories,mode)
        assert 'Previous model assessment: Mock assessment' in prompt(histories[0],1,'assessment',{S:.02,'patient_memory':'Mock assessment'})
        assert 'Mock assessment' not in prompt(histories[1],0,'assessment',None)
        n=len(calls); process(a,histories[0],'assessment',fake); assert len(calls)==n
        subprocess.run([sys.executable,str(here/'evaluate_patient_memory.py'),'--targets',str(inp/'infection_labels.csv'),'--pred','today',str(a.out/'restricted/today_predictions.csv'),'--pred','assessment',str(a.out/'restricted/assessment_predictions.csv'),'--out',str(root/'eval'),'--bootstrap','10'],check=True,capture_output=True)
        assert pd.read_csv(root/'eval/metrics.csv').n_days.eq(len(d)).all()
        print('PASS: synthetic CART, original-fold validation, replay, patient-memory chronology/isolation/resume, matched evaluation. No live model tested.')
if __name__=='__main__': main()
