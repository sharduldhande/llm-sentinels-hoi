"""Fabricated responses only: no network, patient records, GPU, or real model."""
from types import SimpleNamespace
from pathlib import Path
import tempfile, json, csv
from local_vllm import GEMMA, LocalVLLM
from run_predictions import predict, run
from memory_models import LocalSummary, Memory

class Mock(LocalVLLM):
    def __init__(self):
        super().__init__('http://127.0.0.1:8000', revision='a'*40)
        self.n=50; self.answer='{"infection_probability":0.125}'; self.reason='stop'
    def request(self, endpoint, payload=None):
        if endpoint=='/v1/models': return {'data':[{'id':GEMMA,'root':'/cache/snapshots/'+'a'*40,'max_model_len':8192}]}
        if endpoint=='/version': return {'version':'synthetic'}
        if endpoint=='/tokenize':
            assert payload['chat_template_kwargs']=={'enable_thinking':False}
            return {'count':self.n}
        assert endpoint=='/v1/chat/completions'
        assert payload['model']==GEMMA and payload['chat_template_kwargs']=={'enable_thinking':False}
        if 'response_format' in payload:
            assert payload['response_format']['json_schema']['schema']['required']==['infection_probability']
        return {'model':GEMMA,'choices':[{'finish_reason':self.reason,'message':{'content':self.answer}}],
                'usage':{'prompt_tokens':50,'completion_tokens':9,'prompt_tokens_details':{'cached_tokens':3}}}

if __name__=='__main__':
    mock=Mock(); assert len(mock.check_model(GEMMA))==64
    assert mock.identity['revision_verified_from_snapshot_path']
    for url in ('https://example.org','http://example.org:8000','http://localhost:8000/v1'):
        try: LocalVLLM(url)
        except ValueError: pass
        else: raise AssertionError('Nonlocal or malformed URL accepted')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); model='full_history'
        rows=[dict(subject_id=i,hadm_id=i,cutoff='2150-01-01 00:00:00',hospital_day=1,memory_model=model,input_variant='original',context='Synthetic WBC 9.0 K/uL',memory_token_accounting_complete=True) for i in range(1,5)]
        (root/(model+'__original.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        a=SimpleNamespace(input_dir=root,out=root/'predictions',models=[model],variants=['original'],max_admissions=0,seed=42,llm_model=GEMMA,temperature=0.,num_ctx=8192,num_predict=128,repeats=1,ollama_url='http://127.0.0.1:11434',resume=False,progress_every=100,workers=4)
        run(a,mock)
        with (a.out/'predictions.csv').open() as f: data=list(csv.DictReader(f))
        assert len(data)==4 and all(r['infection_probability']=='0.125' and r['prediction_cached_tokens']=='3' and not r['ollama_total_seconds'] for r in data)
        cfg=json.loads((a.out/'prediction_config.json').read_text()); assert cfg['backend']=='vllm' and cfg['model_identity']['revision']=='a'*40
        a.resume=True;run(a,mock)
        mock.n=8100; assert predict(rows[0],1,a,mock)['error_code']=='context_budget_guard'
        mock.n=50;mock.reason='length';assert predict(rows[0],1,a,mock)['error_code']=='incomplete_generation'
        mock.reason='stop';mock.answer='{"infection_probability":2}';assert predict(rows[0],1,a,mock)['error_code']=='invalid_probability'
        mock.answer='Day 1: WBC 9.0 K/uL';summ=LocalSummary('http://127.0.0.1:8000',GEMMA,'vllm');summ.vllm=mock;owner=Memory()
        assert summ('Synthetic log',1200,owner)==mock.answer and owner.update_calls==1 and owner.update_input_tokens==50
    print('vLLM adapter tests passed: identity, loopback-only URLs, structured output, token usage, four workers, resume, over-budget/invalid outputs, memory summary.')
