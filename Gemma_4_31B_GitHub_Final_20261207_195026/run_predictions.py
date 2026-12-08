"""Generate research-only HOI risk scores from memory_models.py JSONL files.
Standard library only. Requires an approved local vLLM (default) or Ollama server, cloud disabled.
Never reads outcome labels; never sends identifiers or metadata in the prompt.
SQLite checkpoints allow safe resumption; CSV files are exported for evaluation.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sqlite3
import sys
import time
import threading
from collections import deque
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.parse import urlsplit

from local_vllm import LocalVLLM, GEMMA

MODELS = ('full_history', 'sliding_window', 'mem0', 'letta', 'optmem')
VARIANTS = ('original', 'reformatted', 'repeated')
SYSTEM = ('You are a research prediction model. Use only the supplied observations '
          'available before the current prediction cutoff. Estimate the probability '
          'of a first culture-confirmed hospital-onset infection beginning in the next '
          '24 hours, assuming the patient is currently at risk. Missing laboratory '
          'measurements are unknown, not normal or zero. Do not invent measurements '
          'or diagnoses. Return only a JSON object with infection_probability, '
          'a numeric value between 0 and 1. Do not include explanations.')
SCHEMA = {'type': 'object', 'properties': {'infection_probability': {'type': 'number', 'minimum': 0, 'maximum': 1}},
          'required': ['infection_probability'], 'additionalProperties': False}
FIELDS = ['subject_id','hadm_id','cutoff','hospital_day','memory_model','input_variant','repeat_index','seed',
          'llm_model','infection_probability','status','error_code','prediction_input_tokens','prediction_output_tokens',
          'prediction_cached_tokens','prediction_seconds','ollama_total_seconds','context_chars','memory_seconds',
          'memory_llm_calls','memory_input_tokens','memory_output_tokens','memory_token_accounting_complete']

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError('Redirect refused: only the configured local server is allowed.')

class LocalOllama:
    def __init__(self, url, timeout):
        p = urlsplit(url)
        if p.scheme != 'http' or p.hostname not in ('127.0.0.1','localhost','::1') or p.username or p.password or p.path not in ('','/') or p.query or p.fragment:
            raise ValueError('Use a loopback Ollama URL (http://127.0.0.1:11434).')
        self.url, self.timeout = url.rstrip('/'), timeout
        self._local = threading.local()

    @property
    def http(self):
        if not hasattr(self._local, 'http'):
            self._local.http = build_opener(ProxyHandler({}), NoRedirect())
        return self._local.http

    def request(self, endpoint, payload=None):
        request = Request(self.url + endpoint, data=None if payload is None else json.dumps(payload).encode('utf-8'),
                          headers={'Content-Type':'application/json'})
        try:
            with self.http.open(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as e:
            raise RuntimeError(f'Local Ollama HTTP {e.code}. Check the server/model; no response body logged.') from None
        except (URLError, TimeoutError, OSError):
            raise RuntimeError('Local Ollama unavailable or timed out. Check the server and resume.') from None
        except (ValueError, UnicodeError):
            raise RuntimeError('Invalid response from local Ollama.') from None
        if not isinstance(result, dict) or result.get('error'):
            raise RuntimeError('Local Ollama returned an error (details suppressed).')
        return result

    def check_model(self, model):
        if 'cloud' in model.lower() or '://' in model or not model.strip():
            raise ValueError('Specify an installed local model, not a cloud model.')
        name = model if ':' in model else model + ':latest'
        for item in self.request('/api/tags').get('models', []):
            if name in (item.get('name'), item.get('model')) and item.get('digest'):
                if item.get('remote_model') or item.get('remote_host') or item.get('size', 0) <= 0:
                    raise ValueError('Remote or empty model rejected.')
                return item['digest']
        raise ValueError(f'Model {name} not installed locally. Run ollama pull before processing data.')


def contexts(path, model, variant):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r['memory_model'] != model or r['input_variant'] != variant:
                raise ValueError('Context file does not match its model/variant name.')
            if not isinstance(r['context'], str) or not r['context'].strip():
                raise ValueError('Empty or invalid context.')
            for field in ('hadm_id','subject_id','hospital_day'):
                if type(r[field]) is not int or r[field] <= 0:
                    raise ValueError('Invalid context metadata.')
            t = datetime.fromisoformat(r['cutoff'])
            if t.tzinfo is not None or t != t.replace(hour=0, minute=0, second=0, microsecond=0):
                raise ValueError('Expected naive midnight cutoff.')
            r['cutoff'] = t.isoformat(sep=' ')
            yield r


def key(r):
    return (r['hadm_id'], r['cutoff'], r['subject_id'], r['hospital_day'])


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def preflight(files, max_admissions, seed):
    # Exact common keys, no silently mismatched model cohorts.
    first = None
    for model, variant, path in files:
        keys = set()
        for r in contexts(path, model, variant):
            k = key(r)
            if k in keys:
                raise ValueError('Duplicate prediction key in a context file.')
            keys.add(k)
        if not keys:
            raise ValueError('Empty context file.')
        if first is None:
            first = keys
        elif keys != first:
            raise ValueError('Context files do not contain identical prediction keys. Generate matched cohorts first.')
    # A unique admission/cutoff must not have inconsistent patient/day metadata.
    if len({k[:2] for k in first}) != len(first):
        raise ValueError('Inconsistent admission/cutoff metadata.')
    admissions = sorted({k[0] for k in first})
    if max_admissions and max_admissions < len(admissions):
        admissions = random.Random(seed).sample(admissions, max_admissions)
    chosen = set(admissions)
    return chosen, sum(k[0] in chosen for k in first)


def parse_score(response):
    obj = json.loads(response)
    if not isinstance(obj, dict) or set(obj) != {'infection_probability'}:
        raise ValueError('Unexpected output fields.')
    v = obj['infection_probability']
    if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError('Invalid probability.')
    return float(v)


def predict(r, repeat, args, client):
    seed = args.seed if getattr(args, 'repeat_seed_mode', 'increment') == 'fixed' else (args.seed + repeat - 1) % (2**31)
    result = {f: r.get(f) for f in FIELDS}
    result.update(repeat_index=repeat, seed=seed, llm_model=args.llm_model, status='ok',
                  infection_probability=None, error_code=None, context_chars=len(r['context']))
    # Conservative byte-based guard for English laboratory text. It is not an exact tokenizer.
    # Leave room for system text, template, and generated output; never trim history here.
    prompt = r['context']
    is_vllm = isinstance(client, LocalVLLM)
    messages = client.messages(prompt, SYSTEM) if is_vllm else None
    too_long = (client.count(args.llm_model, messages) + args.num_predict > args.num_ctx if is_vllm else
                len((SYSTEM + prompt).encode('utf-8')) + 512 + args.num_predict > args.num_ctx)
    if too_long:
        result.update(status='failed', error_code='context_budget_guard')
        return result
    payload = {'model': args.llm_model, 'system': SYSTEM, 'prompt': prompt,
               'format': SCHEMA, 'stream': False, 'keep_alive': '10m',
               'options': {'temperature': args.temperature, 'seed': seed, 'num_ctx': args.num_ctx,
                           'num_predict': args.num_predict}}
    start = time.perf_counter()
    response = (client.generate(args.llm_model, messages, args.num_predict, seed, args.temperature, SCHEMA)
                if is_vllm else client.request('/api/generate', payload))
    result['prediction_seconds'] = round(time.perf_counter() - start, 6)
    for dest, src in [('prediction_input_tokens','prompt_eval_count'), ('prediction_output_tokens','eval_count'), ('prediction_cached_tokens','prompt_eval_cached_count')]:
        v = response.get(src)
        result[dest] = v if type(v) is int and v >= 0 else None
    d = response.get('total_duration')
    result['ollama_total_seconds'] = d/1e9 if type(d) is int and d >= 0 else None
    if response.get('done') is not True or response.get('done_reason') == 'length':
        result.update(status='failed', error_code='incomplete_generation')
    elif result['prediction_input_tokens'] is None or result['prediction_output_tokens'] is None:
        result.update(status='failed', error_code='missing_token_counts')
    elif (result['prediction_input_tokens'] + args.num_predict > args.num_ctx if is_vllm else
          result['prediction_input_tokens'] + args.num_predict >= args.num_ctx):
        result.update(status='failed', error_code='possible_context_truncation')
    else:
        try:
            result['infection_probability'] = parse_score(response.get('response', ''))
        except (ValueError, TypeError, OverflowError):
            result.update(status='failed', error_code='invalid_probability')
    return result


def export(db, out):
    tmp = out / 'predictions.csv.tmp'
    summary = {}
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for (raw,) in db.execute('SELECT result FROM predictions ORDER BY id'):
            r = json.loads(raw); w.writerow(r)
            k = (r['memory_model'], r['input_variant'], r['repeat_index'])
            s = summary.setdefault(k, {'memory_model':k[0], 'input_variant':k[1], 'repeat_index':k[2], 'attempted':0, 'successful':0, 'failed':0, 'input_tokens_sum':0, 'output_tokens_sum':0, 'seconds_sum':0})
            s['attempted'] += 1
            if r['status'] == 'ok':
                s['successful'] += 1
                s['input_tokens_sum'] += r['prediction_input_tokens']
                s['output_tokens_sum'] += r['prediction_output_tokens']
                s['seconds_sum'] += r['prediction_seconds']
            else:
                s['failed'] += 1
    tmp.replace(out / 'predictions.csv')
    fields = ['memory_model','input_variant','repeat_index','attempted','successful','failed','avg_prediction_input_tokens','avg_prediction_output_tokens','avg_prediction_seconds']
    with (out / 'prediction_summary.csv.tmp').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for s in summary.values():
            n = s['successful']
            for a,b in [('avg_prediction_input_tokens','input_tokens_sum'), ('avg_prediction_output_tokens','output_tokens_sum'), ('avg_prediction_seconds','seconds_sum')]:
                s[a] = round(s.pop(b)/n, 4) if n else None
            w.writerow(s)
    (out / 'prediction_summary.csv.tmp').replace(out / 'prediction_summary.csv')


def pending_jobs(db, path, model, variant, chosen, repeats, repeat_start=1):
    # The SQLite connection is used only by the main thread.
    for r in contexts(path, model, variant):
        if r['hadm_id'] not in chosen:
            continue
        for rep in range(repeat_start, repeat_start + repeats):
            k = (model, variant, r['hadm_id'], r['cutoff'], rep)
            if not db.execute('SELECT 1 FROM predictions WHERE model=? AND variant=? AND hadm=? AND cutoff=? AND rep=?', k).fetchone():
                yield k, r, rep


def ordered_predictions(jobs, args, client, workers):
    if workers == 1:
        for k, r, rep in jobs:
            yield k, predict(r, rep, args, client)
        return
    # Bounded queue: only workers requests in flight. Commit in input order.
    # Each request is independent and never receives other patient contexts.
    executor = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    jobs = iter(jobs)
    def submit_next():
        item = next(jobs, None)
        if item is not None:
            k, r, rep = item
            pending.append((k, executor.submit(predict, r, rep, args, client)))
    try:
        for _ in range(workers):
            submit_next()
        while pending:
            k, future = pending.popleft()
            yield k, future.result()
            submit_next()
    finally:
        # Stop accepting work; wait for in-flight local HTTP requests to finish.
        # Uncommitted results are regenerated on resume.
        executor.shutdown(wait=True, cancel_futures=True)


def run(args, client):
    files = [(m,v,args.input_dir / f'{m}__{v}.jsonl') for m in args.models for v in args.variants]
    for _,_,p in files:
        if not p.is_file():
            raise ValueError(f'Missing context file: {p}. Run memory_models.py first.')
    chosen, n = preflight(files, args.max_admissions, args.seed)
    digest = client.check_model(args.llm_model)
    config = {'version':1,'models':args.models,'variants':args.variants,'llm_model':args.llm_model,'model_digest':digest,
              'seed':args.seed,'temperature':args.temperature,'num_ctx':args.num_ctx,'num_predict':args.num_predict,
              'repeats':args.repeats,'max_admissions':args.max_admissions,'system_prompt':SYSTEM,'schema':SCHEMA,
              'context_sha256':{p.name:sha256(p) for _,_,p in files},'selected_admissions':len(chosen),
              'prediction_rows_per_configuration':n,'ollama_url':args.ollama_url,
              'planned_predictions':n*len(files)*args.repeats}
    if isinstance(client, LocalVLLM):
        if type(client.max_model_len) is not int or args.num_ctx > client.max_model_len:
            raise ValueError('Requested --num-ctx exceeds server limit or server did not report it.')
        config.pop('ollama_url')
        config.update(version=2, backend='vllm', vllm_url=client.url, model_identity=client.identity,
                      context_budget_method='server_chat_tokenizer', thinking=False, top_p=1.0,
                      prediction_timing='completion request wall time; excludes tokenization preflight')
        if not client.identity['revision_verified_from_snapshot_path']:
            print('WARNING: model revision is not independently verified by server snapshot path.', flush=True)
    # Preserve old Ollama checkpoint configuration exactly for default options.
    repeat_start = getattr(args, 'repeat_start', 1)
    seed_mode = getattr(args, 'repeat_seed_mode', 'increment')
    if repeat_start != 1 or seed_mode != 'increment':
        config.update(repeat_start=repeat_start, repeat_seed_mode=seed_mode)
    out = args.out
    if out.resolve() == args.input_dir.resolve():
        raise ValueError('Output directory must differ from input directory.')
    if args.resume:
        if not (out/'prediction_config.json').is_file() or not (out/'checkpoint.sqlite3').is_file():
            raise ValueError('No existing checkpoint to resume.')
        if json.loads((out/'prediction_config.json').read_text(encoding='utf-8')) != config:
            raise ValueError('Resume settings, model digest, or input files differ. Use the original settings or a fresh folder.')
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError('Output directory not empty. Use a new --out or --resume with identical settings.')
        out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out/'checkpoint.sqlite3')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, model TEXT, variant TEXT, hadm INTEGER, cutoff TEXT, rep INTEGER, result TEXT, UNIQUE(model,variant,hadm,cutoff,rep))')
        db.commit()
        if not args.resume:
            (out/'prediction_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        completed = db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        total = config['planned_predictions']
        print(f'Selected {len(chosen)} admissions, {n} cutoffs per configuration. Planned calls: at most {total}; checkpointed: {completed}.', flush=True)
        workers = getattr(args, 'workers', 1)
        phase_start = time.perf_counter()
        initial_completed = completed
        print(f'Prediction workers: {workers}. Runtime settings are recorded separately from inference settings.', flush=True)
        phase_status = 'interrupted_or_failed'
        try:
            for model, variant, path in files:
                jobs = pending_jobs(db, path, model, variant, chosen, args.repeats, repeat_start)
                predictions = ordered_predictions(jobs, args, client, workers)
                try:
                    for k, result in predictions:
                        db.execute('INSERT INTO predictions(model,variant,hadm,cutoff,rep,result) VALUES (?,?,?,?,?,?)', (*k,json.dumps(result,allow_nan=False)))
                        db.commit()
                        completed += 1
                        if completed == initial_completed + 1 or completed % args.progress_every == 0 or completed == total:
                            elapsed = time.perf_counter() - phase_start
                            rate = (completed - initial_completed) / max(elapsed, 1e-9)
                            print(f'{completed}/{total} saved | {model}/{variant} | repeat {k[-1]} | {result["status"]} | {rate:.2f} new attempts/s', flush=True)
                finally:
                    try:
                        predictions.close()
                    finally:
                        jobs.close()
                export(db,out)
            phase_status = 'completed'
        finally:
            # Keep CSV usable after Ctrl+C or a connection failure. The DB is authoritative.
            export(db,out)
            elapsed = time.perf_counter() - phase_start
            actual_completed = db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
            new_rows = actual_completed - initial_completed
            runtime = {'workers':workers, 'initial_checkpointed':initial_completed,
                       'final_checkpointed':actual_completed, 'new_attempts':new_rows,
                       'wall_seconds_this_phase':round(elapsed,6),
                       'new_attempts_per_second':round(new_rows/max(elapsed,1e-9),6),
                       'status':phase_status}
            with (out/'prediction_runtime.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(runtime,allow_nan=False)+'\n')
            print(f'Phase: {new_rows} new attempts saved in {elapsed:.1f}s ({runtime["new_attempts_per_second"]:.2f} attempts/s).', flush=True)
        print(f'Finished. Output: {out.resolve()}')
    finally:
        db.close()


def self_test():
    import tempfile
    from types import SimpleNamespace
    class Mock:
        def check_model(self, model): return 'synthetic-model-digest'
        def request(self, endpoint, payload):
            assert endpoint == '/api/generate'
            assert set(payload) == {'model','system','prompt','format','stream','keep_alive','options'}
            assert payload['prompt'].startswith('Synthetic observation')
            assert 'subject_id' not in payload['prompt'] and 'hoi_next_24h' not in payload['prompt']
            self.calls += 1
            return {'response':'{"infection_probability":0.125}', 'done':True,'done_reason':'stop','prompt_eval_count':50,'eval_count':9,'total_duration':1000000}
        calls = 0
    assert parse_score('{"infection_probability":0}') == 0
    for bad in ['{"infection_probability":true}','{"infection_probability":"0.5"}','{"infection_probability":1.1}','{"infection_probability":NaN}','{}']:
        try: parse_score(bad)
        except ValueError: pass
        else: raise AssertionError('Accepted invalid score')
    try: LocalOllama('https://example.org',1)
    except ValueError: pass
    else: raise AssertionError('Nonlocal server accepted')
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        for m in MODELS[:2]:
            with (p/f'{m}__original.jsonl').open('w',encoding='utf-8') as f:
                for a in range(1,4):
                    for day in range(1,3):
                        f.write(json.dumps({'subject_id':a,'hadm_id':a,'cutoff':f'2150-01-0{day} 00:00:00','hospital_day':day,
                                            'memory_model':m,'input_variant':'original','context':'Synthetic observation',
                                            'memory_input_tokens':0,'memory_token_accounting_complete':True})+'\n')
        a = SimpleNamespace(input_dir=p,out=p/'results',models=list(MODELS[:2]),variants=['original'],max_admissions=2,seed=42,
                            llm_model='llama3.1:8b',temperature=0.0,num_ctx=8192,num_predict=128,repeats=2,
                            ollama_url='http://127.0.0.1:11434',resume=False,progress_every=100)
        mock = Mock(); run(a,mock)
        assert mock.calls == 16
        with (a.out/'predictions.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        assert len(rows)==16 and all(r['infection_probability']=='0.125' for r in rows)
        assert {r['hadm_id'] for r in rows if r['memory_model']==MODELS[0]} == {r['hadm_id'] for r in rows if r['memory_model']==MODELS[1]}
        a.resume=True; a.workers=4; run(a,mock); assert mock.calls==16
        # Simulate an interrupted old run by removing only its final rows.
        # sqlite3's context manager commits/rolls back, but does not close.
        # Close explicitly so Windows can remove the temporary database.
        with closing(sqlite3.connect(a.out/'checkpoint.sqlite3')) as db:
            with db:
                db.execute('DELETE FROM predictions WHERE id > 8')
        class ConcurrentMock(Mock):
            def __init__(self):
                self.calls=0; self.active=0; self.peak=0; self.lock=threading.Lock()
            def request(self, endpoint, payload):
                with self.lock:
                    self.active+=1; self.peak=max(self.peak,self.active)
                try:
                    time.sleep(0.02)
                    with self.lock:
                        return super().request(endpoint,payload)
                finally:
                    with self.lock: self.active-=1
        parallel=ConcurrentMock(); run(a,parallel)
        assert parallel.calls==8 and parallel.peak>1
        with (a.out/'predictions.csv').open(newline='',encoding='utf-8') as f: recovered=list(csv.DictReader(f))
        keys=lambda data:[(r['memory_model'],r['hadm_id'],r['cutoff'],r['repeat_index'],r['infection_probability']) for r in data]
        assert keys(recovered)==keys(rows)
        # Fail an in-flight request, then resume the saved prefix without duplicates.
        a.out=p/'parallel_error'; a.resume=False
        class Failing(Mock):
            def __init__(self): self.calls=0; self.lock=threading.Lock()
            def request(self, endpoint, payload):
                with self.lock:
                    if self.calls==2: raise RuntimeError('synthetic service failure')
                    return super().request(endpoint,payload)
        try: run(a,Failing())
        except RuntimeError: pass
        else: raise AssertionError('Service error swallowed')
        with closing(sqlite3.connect(a.out/'checkpoint.sqlite3')) as db:
            saved=db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        assert 0<=saved<16
        a.resume=True; parallel=ConcurrentMock(); run(a,parallel)
        assert parallel.calls==16-saved
        with (a.out/'predictions.csv').open(newline='',encoding='utf-8') as f: recovered=list(csv.DictReader(f))
        assert keys(recovered)==keys(rows)
        with closing(contexts(p/'full_history__original.jsonl','full_history','original')) as records:
            r=next(records)
        r['context']='x'*9000
        assert predict(r,1,a,mock)['error_code']=='context_budget_guard' and mock.calls==16
        # Check failure accounting without fabricating an infection score.
        class Bad(Mock):
            def request(self, endpoint, payload): return {'response':'bad','done':True,'prompt_eval_count':50,'eval_count':9}
        r['context']='Synthetic observation'
        assert predict(r,1,a,Bad())['infection_probability'] is None
        assert predict(r,1,a,Bad())['status']=='failed'
        # New identical-input experiment: do not rerun repeat 1; keep seed fixed.
        a.out=p/'fixed_repeat'; a.resume=False; a.repeat_start=2; a.repeats=2; a.repeat_seed_mode='fixed'
        fixed=ConcurrentMock(); run(a,fixed)
        with (a.out/'predictions.csv').open(newline='',encoding='utf-8') as f: extra=list(csv.DictReader(f))
        assert fixed.calls==16 and {r['repeat_index'] for r in extra}=={'2','3'} and {r['seed'] for r in extra}=={'42'}
        a.resume=True; run(a,fixed); assert fixed.calls==16
        print('Stability tests passed: nonoverlapping repeat indices, fixed seed and checkpoint resume.')
        # Mismatched configurations must be rejected before any predictions.
        (p/'sliding_window__original.jsonl').write_text('',encoding='utf-8')
        try: preflight([(m,'original',p/f'{m}__original.jsonl') for m in MODELS[:2]],0,42)
        except ValueError: pass
        else: raise AssertionError('Accepted mismatched cohorts')
    print('Parallel tests passed: concurrent requests, ordered output, existing checkpoint compatibility, service failure and resumption.')
    print('Synthetic tests passed: score validation, local URL restriction, matched sampling, repeated calls, resume, budget guard, failed scores and mismatched cohorts. No real LLM was called.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path('memory_contexts'))
    p.add_argument('--out',type=Path,default=Path('predictions'))
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS[:2]))
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=['original'])
    p.add_argument('--backend',choices=['vllm','ollama'],default='vllm')
    p.add_argument('--llm-model')
    p.add_argument('--vllm-url',default='http://127.0.0.1:8000')
    p.add_argument('--model-revision',help='Optional declared HF commit SHA; verified when server exposes snapshot path.')
    p.add_argument('--ollama-url',default='http://127.0.0.1:11434')
    p.add_argument('--max-admissions',type=int,default=0,help='0 = all; otherwise seeded random admission sample, shared across configurations')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--temperature',type=float,default=0.0)
    p.add_argument('--num-ctx',type=int,default=8192)
    p.add_argument('--num-predict',type=int,default=128)
    p.add_argument('--repeats',type=int,default=1,help='Repeated identical prompts; use matched seeds across models')
    p.add_argument('--repeat-start',type=int,default=1,help='First repeat index (use 2 to reuse existing repeat 1 in a separate output directory)')
    p.add_argument('--repeat-seed-mode',choices=['increment','fixed'],default='increment',help='fixed holds seed constant across identical-input inference calls')
    p.add_argument('--timeout',type=float,default=300)
    p.add_argument('--progress-every',type=int,default=10)
    p.add_argument('--workers',type=int,choices=range(1,5),default=1,help='Concurrent independent prediction requests (default 1; benchmark before increasing)')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--confirm-local-services',action='store_true',help='Confirm approved local server, locally stored model, cloud disabled, data protections in place')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test(); return
    args.llm_model = args.llm_model or (GEMMA if args.backend=='vllm' else 'llama3.1:8b')
    if not args.confirm_local_services: p.error('Verify approved local-only environment and disabled cloud services; then pass --confirm-local-services.')
    if (args.max_admissions<0 or not 0<=args.seed<2**31 or not 0<=args.temperature<=2 or args.num_ctx<1024 or args.num_predict<32 or args.num_predict+512>=args.num_ctx or args.repeats<1 or args.repeat_start<1 or not math.isfinite(args.timeout) or args.timeout<=0 or args.progress_every<1): p.error('Invalid numerical setting.')
    if len(set(args.models))!=len(args.models) or len(set(args.variants))!=len(args.variants): p.error('Duplicate model or variant.')
    try:
        client = LocalVLLM(args.vllm_url,args.timeout,args.model_revision) if args.backend=='vllm' else LocalOllama(args.ollama_url,args.timeout)
        run(args, client)
    except KeyboardInterrupt:
        print('Interrupted. Completed rows are checkpointed; rerun with --resume.',file=sys.stderr); sys.exit(130)
    except (ValueError,RuntimeError,OSError,sqlite3.Error) as e:
        # Error bodies from the inference server are suppressed in LocalOllama.
        print(f'Error: {e}',file=sys.stderr); sys.exit(1)

if __name__ == '__main__':
    main()