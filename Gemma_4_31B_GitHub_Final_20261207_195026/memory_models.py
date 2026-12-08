"""Memory representations for the HOI research experiment (not a clinical tool).

Default: full_history and sliding_window, standard library only. Optional real
Mem0, Letta and OptMem adapters require locally hosted services. All state is
fresh per admission AND input variant. No targets or subgroup files are read.
Run only inside an approved MIMIC environment; never use cloud-backed models.

Output JSONL contains identifiers for joining, plus a separate `context` field.
Pass ONLY context to your later prediction model, not the entire JSON record.
"""
import argparse
import csv
import inspect
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack, contextmanager
from threading import Event
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.parse import urlsplit

from local_vllm import LocalVLLM, GEMMA

MODELS = ('full_history', 'sliding_window', 'mem0', 'letta', 'optmem')
VARIANTS = ('original', 'reformatted', 'repeated')
QUERY = ('Retrieve observations relevant to hospital-onset infection within the next '
         '24 hours, including abnormal or changing laboratory values, inflammatory '
         'markers, kidney function, glucose, and earlier clinical trends.')


SUMMARY_PROMPT = (
    'Rewrite the following research observation log as a compact factual record '
    'in one line of at most {limit} UTF-8 bytes. '
    'Use the format Day N: measurement value unit; measurement value unit. '
    'Copy retained days, measurement names, numbers and units exactly from the log. '
    'Keep recent observations first in priority and omit details if space is limited. '
    'Do not calculate new values or add interpretations. '
    'Return only the compact record.\n\n'
)


SUMMARY_GENERATION_LIMITS = (1024, 2048)
SUMMARY_COMPACT_RETRY = (
    'Keep only the most relevant observations, using short day-labeled entries. '
    'Omit whole observations rather than shortening numbers or units. '
    'Stay well below the stated byte limit.\n\n'
)

class SummaryRejected(RuntimeError):
    """A response failed content/size/completion validation (not a service error)."""


def validate_summary(summary, limit):
    # Fail closed on common refusals; do not store them as patient facts.
    # This is a limited text check, not a factual-accuracy validator.
    normalized = summary.lower().replace('’', "'")
    refusal_markers = (
        "can't provide medical", "cannot provide medical", "can not provide medical",
        "can't summarize", "cannot summarize", "unable to summarize",
        "qualified medical professional", "consult a healthcare professional",
        "consult a medical professional", "consult your doctor",
        "i'm unable to", "i am unable to", "i can't assist", "i cannot assist",
    )
    if any(marker in normalized for marker in refusal_markers):
        raise SummaryRejected('Local summary contained a refusal; no invalid summary was stored. Review on synthetic data.')
    if not summary or len(summary.encode('utf-8')) > limit:
        raise SummaryRejected('Local summary empty or exceeded its byte budget. Use a stronger local model or adjust the budget.')
    return summary


def local_url(url):
    p = urlsplit(url)
    if p.scheme != 'http' or p.hostname not in ('localhost', '127.0.0.1', '::1') or p.username or p.password or p.query or p.fragment:
        raise ValueError('Use an explicitly local HTTP endpoint, not a cloud service.')
    return url.rstrip('/')


def local_model(model):
    if not model or 'cloud' in model.lower() or '://' in model:
        raise ValueError('Specify an installed local model, not a cloud model.')
    return model


def read_histories(path):
    seen = set()
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            h = json.loads(line)
            hid = int(h['hadm_id'])
            if hid in seen:
                raise ValueError('Duplicate admission in histories file.')
            seen.add(hid)
            if not isinstance(h['patient_info'], str) or not h['days']:
                raise ValueError('Missing demographics or history.')
            prev = None
            for i, d in enumerate(h['days'], 1):
                t = datetime.fromisoformat(d['cutoff'])
                if t.time() != datetime.min.time() or int(d['hospital_day']) != i:
                    raise ValueError('Expected consecutive hospital days at midnight.')
                if prev is not None and t - prev != timedelta(days=1):
                    raise ValueError('Nonconsecutive cutoffs.')
                if not isinstance(d['text'], str) or not d['text'].strip():
                    raise ValueError('Missing observation text.')
                prev = t
            yield h


def variant_text(text, variant):
    lines = text.splitlines()
    if variant == 'original':
        return text
    if variant == 'reformatted':
        return ' | '.join(lines)
    if variant == 'repeated':
        # Repeat exactly one observation, with its original time/day unchanged.
        if len(lines) > 1 and not lines[1].startswith('No selected'):
            lines.insert(2, lines[1])
        return '\n'.join(lines)
    raise ValueError('Unknown input variant.')


class Memory:
    def __init__(self):
        self.update_input_tokens = 0
        self.update_output_tokens = 0
        self.update_calls = 0
        self.accounting_complete = True

    def close(self):
        pass

    def stats(self):
        return dict(memory_llm_calls=self.update_calls,
                    memory_input_tokens=self.update_input_tokens if self.accounting_complete else None,
                    memory_output_tokens=self.update_output_tokens if self.accounting_complete else None,
                    memory_token_accounting_complete=self.accounting_complete)


class FullHistory(Memory):
    def __init__(self):
        super().__init__()
        self.days = []

    def update(self, text):
        self.days.append(text)

    def context(self):
        return '\n\n'.join(self.days)


class SlidingWindow(FullHistory):
    def __init__(self, window=3):
        super().__init__()
        if window < 1:
            raise ValueError('Window must be positive.')
        self.window = window

    def update(self, text):
        super().update(text)
        self.days = self.days[-self.window:]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError('Unexpected redirect from local LLM service.')


class LocalSummary:
    """Local Ollama or vLLM generation; no remote HTTP endpoints."""
    def __init__(self, url, model, backend="ollama", revision=None):
        self.backend = backend
        self.vllm = LocalVLLM(url, 300, revision) if backend == "vllm" else None
        self.url = local_url(url)
        self.model = local_model(model)
        self.http = build_opener(ProxyHandler({}), NoRedirect())

    def __call__(self, text, limit, owner):
        base_prompt = SUMMARY_PROMPT.format(limit=limit)
        retry_instruction = ''
        for attempt, num_predict in enumerate(SUMMARY_GENERATION_LIMITS):
            prompt = base_prompt + retry_instruction + text
            payload = {'model': self.model, 'prompt': prompt, 'stream': False,
                       'options': {'temperature': 0, 'num_predict': num_predict, 'seed': 42}}
            req = Request(self.url + '/api/generate', data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
            # Retry only locally; never log clinical prompts or response content.
            if self.vllm:
                data = self.vllm.generate(self.model, self.vllm.messages(prompt), num_predict)
            else:
                with self.http.open(req, timeout=300) as r:
                    data = json.load(r)
            owner.update_calls += 1
            if any(type(data.get(k)) is not int or data[k] < 0 for k in ('prompt_eval_count','eval_count')):
                owner.accounting_complete = False
            owner.update_input_tokens += int(data.get('prompt_eval_count') or 0)
            owner.update_output_tokens += int(data.get('eval_count') or 0)
            summary = ' '.join(data.get('response', '').split())
            incomplete = data.get('done') is not True or data.get('done_reason') == 'length'
            oversized = len(summary.encode('utf-8')) > limit
            if not incomplete:
                # Do not retry a refusal or silently accept an empty response.
                # Check refusal markers before handling an oversized response.
                validate_summary(summary, max(limit, len(summary.encode('utf-8'))))
                if not oversized:
                    return validate_summary(summary, limit)
            if attempt + 1 == len(SUMMARY_GENERATION_LIMITS):
                reason = 'incomplete generation' if incomplete else 'byte-budget overflow'
                raise SummaryRejected(f'Local summary failed after {attempt + 1} attempts: {reason}; '
                                   f'done={data.get("done")}, done_reason={data.get("done_reason")}, '
                                   f'eval_count={data.get("eval_count")}, '
                                   f'summary_bytes={len(summary.encode("utf-8"))}, limit={limit}. '
                                   'No invalid summary was stored.')
            if oversized:
                retry_instruction = SUMMARY_COMPACT_RETRY
            print('Local summary retry: ' + ('incomplete generation' if incomplete else 'byte-budget overflow')
                  + f'; output token cap {num_predict} -> {SUMMARY_GENERATION_LIMITS[attempt + 1]}.', flush=True)



class Mem0Memory(Memory):
    """Actual Mem0 OSS semantic retrieval, with optional LLM fact extraction.
    One UUID scope per admission/variant; no sharing with other experiments.
    """
    def __init__(self, client, top_k=3, infer=False):
        super().__init__()
        self.client, self.top_k, self.infer = client, top_k, infer
        self.scope = uuid.uuid4().hex
        self.latest = ''
        self.archived = 0
        # SDK may not expose LLM/embedding costs; do not report them as zero.
        self.accounting_complete = not infer
        self.update_calls = 0 if not infer else None

    def update(self, text):
        if self.latest:
            self.client.add(self.latest, user_id=self.scope, infer=self.infer)
            self.archived += 1
        self.latest = text

    def context(self):
        if not self.archived:
            return self.latest
        kwargs = inspect.signature(self.client.search).parameters
        query = QUERY + '\nCurrent observations:\n' + self.latest
        if 'top_k' in kwargs:
            result = self.client.search(query, filters={'user_id': self.scope}, top_k=self.top_k, rerank=False)
        else:  # Older Mem0 OSS versions.
            result = self.client.search(query, user_id=self.scope, limit=self.top_k)
        records = result['results'] if isinstance(result, dict) else result
        older = [r['memory'] for r in records[:self.top_k] if r.get('memory')]
        return '\n\n'.join(older + [self.latest])

    def close(self):
        if self.archived:
            self.client.delete_all(user_id=self.scope)


def extractive_core(text, limit):
    """Copy complete records from the preceding observed day, without an LLM."""
    lines = text.splitlines()
    if len(lines) == 1 and ' | ' in lines[0]:
        lines = lines[0].split(' | ')
    if not lines:
        raise ValueError('Empty archived observation.')
    # Preserve the day heading and complete measurement lines. No partial numbers.
    result = lines[0].strip()
    if not result or len(result.encode('utf-8')) > limit:
        raise ValueError('Archived day heading exceeds core memory budget.')
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        candidate = result + ' | ' + line
        if len(candidate.encode('utf-8')) <= limit:
            result = candidate
    return validate_summary(result, limit)


class LettaMemory(Memory):
    """Actual Letta core blocks and archival search, managed by this script.
    Not an autonomous Letta decision agent: prediction is deliberately external.
    """
    def __init__(self, client, model, embedding, summarize, top_k=3, core_bytes=1200,
                 fast_core_read=False, verify_core_readback=False):
        super().__init__()
        self.client, self.top_k = client, top_k
        self.summarize, self.core_bytes = summarize, core_bytes
        self.core = ''
        self.fast_core_read = fast_core_read
        self.verify_core_readback = verify_core_readback
        self.update_confirmed = False
        self.summary_fallbacks = 0
        self.latest = ''
        self.archived = 0
        self.agent = client.agents.create(name='hoi-' + uuid.uuid4().hex,
                                          model=model, embedding=embedding,
                                          memory_blocks=[{'label': 'clinical_core', 'value': 'No earlier observations.',
                                                          'limit': core_bytes, 'description': 'Summary of earlier observed laboratory history.'}])
        try:
            blocks = list(client.agents.blocks.list(agent_id=self.agent.id))
            self.block = next(b for b in blocks if b.label == 'clinical_core')
        except Exception:
            client.agents.delete(self.agent.id)
            raise

    def update(self, text):
        if self.latest:
            passages = self.client.agents.passages
            if hasattr(passages, 'create'):
                passages.create(agent_id=self.agent.id, text=self.latest)
            else:
                passages.insert(agent_id=self.agent.id, content=self.latest)
            self.archived += 1
            try:
                self.core = self.summarize(self.core + '\n' + self.latest, self.core_bytes, self)
            except SummaryRejected:
                # V4 would abort here. Retain the preceding raw day instead of
                # accepting an invalid summary; older history remains in archive.
                # Do not catch network, database, or other infrastructure errors.
                self.core = extractive_core(self.latest, self.core_bytes)
                self.summary_fallbacks += 1
                print('Letta summary fallback: retained complete preceding-day observations.', flush=True)
            updated = self.client.blocks.update(self.block.id, value=self.core)
            # Only skip a later GET when the server's update response explicitly
            # confirms the identical value. Otherwise use the original V5 read.
            self.update_confirmed = (getattr(updated, 'value', None) == self.core)
        self.latest = text

    def context(self):
        older = []
        if self.archived:
            results = self.client.agents.passages.search(agent_id=self.agent.id,
                        query=QUERY + '\n' + self.latest, top_k=self.top_k)
            items = results.results if hasattr(results, 'results') else results
            older = [getattr(r, 'content', None) or getattr(r, 'text', '') for r in items[:self.top_k]]
            if self.verify_core_readback or not (self.fast_core_read and self.update_confirmed):
                stored = self.client.blocks.retrieve(self.block.id).value
                if self.verify_core_readback and stored != self.core:
                    raise RuntimeError('Letta core readback differs from submitted value; fast path not verified.')
                if self.verify_core_readback and not self.update_confirmed:
                    raise RuntimeError('Letta update response did not confirm the core value; use normal readback.')
                self.core = stored
        sections = []
        if self.core:
            sections.append('Core summary of earlier observations:\n' + self.core)
        if older:
            sections.append('Retrieved earlier observations:\n' + '\n\n'.join(older))
        sections.append(self.latest)
        return '\n\n'.join(sections)

    def close(self):
        self.client.agents.delete(self.agent.id)


OPTMEM_ENTRY_BYTES = 280
OPTMEM_NAP = re.compile(r'^Compress memories #(\d+-\d+) into one line of at most (\d+) (?:bytes|characters)\.', re.M)
OPTMEM_RECORD = re.compile(r'^\s*#(\d+(?:-\d+)?)\s+(.+)$')


def optmem_records(output):
    records = []
    for line in output.splitlines():
        m = OPTMEM_RECORD.fullmatch(line)
        if m:
            payload = m.group(2)
            if '-' not in m.group(1):
                payload = re.sub(r'^\d{4}-\d{2}-\d{2}\s+', '', payload)
            records.append(payload)
    return records


def optmem_entries(text, limit=OPTMEM_ENTRY_BYTES):
    """Pack whole measurements within one day's notes, preserving all facts."""
    lines = text.splitlines()
    if len(lines) == 1 and ' | ' in lines[0]:
        lines = lines[0].split(' | ')
    heading = lines[0].strip()
    if not heading or len(heading.encode('utf-8')) > limit:
        raise ValueError('OptMem day heading is empty or exceeds entry budget.')
    entry = heading
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        candidate = entry + ' | ' + line
        if len(candidate.encode('utf-8')) <= limit:
            entry = candidate
        else:
            if entry == heading:
                raise ValueError('One complete OptMem observation exceeds entry budget.')
            yield entry
            entry = heading + ' | ' + line
            if len(entry.encode('utf-8')) > limit:
                raise ValueError('One complete OptMem observation exceeds entry budget.')
    yield entry


class OptMemMemory(Memory):
    """Actual upstream memo CLI, isolated per admission. Wake-only retrieval."""
    def __init__(self, memo, summarize, work_dir, wake_lines=8):
        super().__init__()
        self.memo = Path(memo).resolve()
        if not self.memo.is_file():
            raise FileNotFoundError('Provide the original OptMem memo Python script.')
        self.summarize = summarize
        self.summary_fallbacks = 0
        self.temp = tempfile.TemporaryDirectory(prefix='optmem-', dir=work_dir)
        self.env = dict(os.environ, MEMORY_DIR=str(Path(self.temp.name) / 'memory'), PYTHONIOENCODING='utf-8')
        self.latest = ''
        try:
            self.run('init')
            self.run('config', 'WAKE_LINES=' + str(wake_lines), 'ENTRY_CHARS=280')
        except BaseException:
            self.temp.cleanup()
            raise

    def run(self, *args):
        p = subprocess.run([sys.executable, str(self.memo), *args], env=self.env,
                           capture_output=True, text=True, encoding='utf-8', timeout=120)
        if p.returncode:
            raise RuntimeError('OptMem CLI failed at ' + args[0] + '; inspect locally with synthetic data.')
        return p.stdout

    def settle(self, output):
        seen = set()
        while (m := OPTMEM_NAP.search(output)):
            block, limit = m.group(1), int(m.group(2))
            if block in seen or limit != OPTMEM_ENTRY_BYTES:
                raise RuntimeError('Unexpected repeated OptMem merge or entry budget.')
            seen.add(block)
            # Use only the actual merge records, not CLI instructions or wall-clock dates.
            records = optmem_records(output[m.end():].split('Run:', 1)[0])
            if not records:
                raise RuntimeError('OptMem merge prompt has no parseable records.')
            try:
                summary = self.summarize('\n'.join(records), limit, self)
            except SummaryRejected:
                # Copy an intact, most recent input record (raw or prior summary).
                # This is lossy for older observations but never invents new values.
                summary = validate_summary(records[-1], limit)
                self.summary_fallbacks += 1
            output = self.run('nap', block, summary)
        if 'Nothing left to compress.' not in output and not re.search(r'Saved as #\d+\.', output):
            raise RuntimeError('Unrecognized OptMem note/nap completion.')

    def update(self, text):
        if self.latest:
            for entry in optmem_entries(self.latest):
                self.settle(self.run('note', entry))
        self.latest = text

    def context(self):
        output = self.run('wake')
        records = []
        seen = set()
        while True:
            records.extend(optmem_records(output.split('You are awake.', 1)[0]))
            next_part = re.search(r'Not awake yet\. Run: .*? wake (\d+) (\d+)', output)
            if not next_part:
                if 'You are awake.' not in output or OPTMEM_NAP.search(output):
                    raise RuntimeError('Unexpected OptMem wake output or unsettled compression.')
                break
            part = next_part.groups()
            if part in seen:
                raise RuntimeError('Repeated OptMem wake page.')
            seen.add(part)
            output = self.run('wake', *part)
        return '\n\n'.join(records + [self.latest])

    def close(self):
        self.temp.cleanup()


def make_summary(args):
    backend = getattr(args, 'backend', 'ollama')
    return LocalSummary(args.vllm_url if backend=='vllm' else args.ollama_url,
                        args.llm_model, backend, getattr(args,'model_revision',None))


def make_mem0(args, work_dir):
    os.environ['MEM0_TELEMETRY'] = 'false'
    from mem0 import Memory as Mem0
    url = local_url(args.ollama_url)
    llm = {'provider': 'ollama', 'config': {'model': local_model(args.llm_model), 'temperature': 0, 'ollama_base_url': url}}
    embedder = {'provider': 'ollama', 'config': {'model': local_model(args.embedding_model), 'ollama_base_url': url}}
    if getattr(args,'backend','ollama') == 'vllm':
        llm_url = LocalVLLM(args.vllm_url).url + '/v1'
        embedding_url = LocalVLLM(args.embedding_url).url + '/v1'
        llm = {'provider':'openai','config':{'model':local_model(args.llm_model),'temperature':0,'api_key':'LOCAL_ONLY','openai_base_url':llm_url}}
        embedder = {'provider':'openai','config':{'model':local_model(args.embedding_model),'api_key':'LOCAL_ONLY','openai_base_url':embedding_url,'embedding_dims':args.embedding_dims}}
        # Never let missing SDK config silently fall back to a cloud URL.
        os.environ['OPENAI_API_KEY'] = 'LOCAL_ONLY'
        os.environ['OPENAI_BASE_URL'] = llm_url
        os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
    client = Mem0.from_config({
        'llm': llm,
        'embedder': embedder,
        'vector_store': {'provider': 'qdrant', 'config': {'collection_name': 'hoi_' + uuid.uuid4().hex,
                         'path': str(work_dir / 'qdrant'), 'embedding_model_dims': args.embedding_dims}},
        'history_db_path': str(work_dir / 'mem0_history.db'),
    })
    if getattr(args,'backend','ollama') == 'vllm':
        for component, expected in ((client.llm,llm_url),(client.embedding_model,embedding_url)):
            sdk = getattr(component,'client',None)
            if str(getattr(sdk,'base_url','')).rstrip('/') != expected:
                raise RuntimeError('Cannot verify Mem0 SDK local endpoint; stop and inspect SDK version.')
    return client



def close_mem0(client):
    """Release both SQLite history and embedded Qdrant before deleting files."""
    qdrant_client = client.vector_store.client
    try:
        if callable(getattr(client, 'close', None)):
            client.close()
    finally:
        qdrant_client.close()


@contextmanager
def mem0_worker(args, work_dir, index, make_client=make_mem0):
    """One persistent, thread-owned Mem0 client and private database per slot.

    Creating, using and closing the client on the same thread also avoids
    relying on SQLite cross-thread behavior. Admissions still get fresh scopes.
    """
    directory = work_dir / ('mem0-worker-' + str(index) + '-' + uuid.uuid4().hex)
    directory.mkdir()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'mem0-{index}') as pool:
        client = pool.submit(make_client, args, directory).result()
        try:
            yield pool, client
        finally:
            # The executor waits for any outstanding admission before closing.
            pool.submit(close_mem0, client).result()


def mem0_batches(histories, variant, args, work_dir, make_client=make_mem0):
    """Bounded parallel Mem0 admissions; ordered results, isolated databases.

    Reuse one SDK client per worker instead of initializing it per admission.
    Only the caller commits completed admissions to the checkpoint.
    """
    source = iter(histories)
    pending = deque()
    stop = Event()
    def job(h, client):
        return admission_batch(h, 'mem0', variant,
                               lambda name: Mem0Memory(client, args.top_k, args.mem0_infer), stop)
    def submit(slot, history):
        pool, client = slot
        pending.append((slot, pool.submit(job, history, client)))
    with ExitStack() as stack:
        try:
            # Start only as many workers as there are admissions left.
            for i in range(args.workers):
                try:
                    h = next(source)
                except StopIteration:
                    break
                slot = stack.enter_context(mem0_worker(args, work_dir, i, make_client))
                submit(slot, h)
            while pending:
                slot, future = pending[0]
                batch = future.result()
                pending.popleft()
                yield batch
                try:
                    h = next(source)
                except StopIteration:
                    continue
                submit(slot, h)
        finally:
            stop.set()
            for _, future in pending:
                future.cancel()
            # ExitStack closes each SDK on its owning executor, after pending
            # requests finish. No database files are removed until all close.


def iter_contexts(history, model_name, memory, variant='original', stop=None):
    """Yield one context at a time; no future days, outcomes or identifiers in text."""
    for d in history['days']:
        if stop is not None and stop.is_set():
            raise InterruptedError('Admission cancelled between days.')
        start = time.perf_counter()
        before = memory.stats()
        fallback_before = getattr(memory, "summary_fallbacks", 0)
        memory.update(variant_text(d['text'], variant))
        body = memory.context()
        after = memory.stats()
        context = history['patient_info'] + '\n\n' + body
        metrics = {}
        for k in ('memory_llm_calls', 'memory_input_tokens', 'memory_output_tokens'):
            metrics[k] = None if after[k] is None or before[k] is None else after[k] - before[k]
        yield {'subject_id': history['subject_id'], 'hadm_id': history['hadm_id'],
               'cutoff': d['cutoff'], 'hospital_day': d['hospital_day'], 'memory_model': model_name,
               'input_variant': variant, 'context': context, 'context_chars': len(context),
               'context_words': len(context.split()), 'memory_seconds': round(time.perf_counter() - start, 6),
               **metrics, 'memory_token_accounting_complete': after['memory_token_accounting_complete'],
               'summary_fallbacks': getattr(memory, 'summary_fallbacks', 0) - fallback_before,
               'summary_fallback_previously_used': bool(getattr(memory, 'summary_fallbacks', 0))}


def admission_batch(history, name, variant, factory, stop=None):
    if stop is not None and stop.is_set():
        raise InterruptedError('Admission cancelled before starting.')
    memory = factory(name)
    try:
        return list(iter_contexts(history, name, memory, variant, stop=stop))
    finally:
        memory.close()


def letta_batch(history, variant, args, stop=None):
    # Each admission owns its client, summarizer and fresh Letta agent.
    # No mutable client or memory state is shared between worker threads.
    if stop is not None and stop.is_set():
        raise InterruptedError('Admission cancelled before starting.')
    from letta_client import Letta
    client = Letta(base_url=local_url(args.letta_url))
    try:
        def factory(name):
            return LettaMemory(client, args.letta_model, args.letta_embedding,
                               make_summary(args),
                               args.top_k, args.core_bytes, args.fast_core_read,
                               args.verify_core_readback)
        return admission_batch(history, 'letta', variant, factory, stop)
    finally:
        if callable(getattr(client, 'close', None)):
            client.close()


def ordered_batches(histories, job, workers):
    """Bounded concurrency, ordered commits, and cancellation between days.

    At most workers admissions are in flight; the main thread alone writes JSONL.
    A slow/failed early admission can delay later commits. Uncommitted work is
    regenerated on resume; no out-of-order records enter a checkpoint.
    """
    stop = Event()
    if workers == 1:
        for h in histories:
            yield job(h, stop)
        return
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='memory')
    pending = deque()
    source = iter(histories)
    def submit_next():
        try:
            h = next(source)
        except StopIteration:
            return
        pending.append(pool.submit(job, h, stop))
    try:
        for _ in range(workers):
            submit_next()
        while pending:
            # Keep the oldest future in the queue until its result is accepted.
            batch = pending[0].result()
            pending.popleft()
            yield batch
            submit_next()
    finally:
        stop.set()
        for future in pending:
            future.cancel()
        # Running requests cannot be interrupted safely; allow agent cleanup.
        pool.shutdown(wait=True, cancel_futures=True)


def compatible_settings(saved, current):
    """Allow older checkpoints only when all non-runtime settings match."""
    if saved.get('script_version') not in ('5', '6', '7', '8'):
        return False
    return ({k: v for k, v in saved.items() if k != 'script_version'} ==
            {k: v for k, v in current.items() if k != 'script_version'})


def save_config(path, record):
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def recover_prefix(path, histories, model, variant):
    """Read an interrupted output, accepting only complete chronological admissions.

    A torn final line or incomplete final admission is discarded. Any earlier
    mismatch is an error, not permission to silently skip patient-days.
    """
    raw = Path(path).read_bytes().splitlines(keepends=True)
    records = []
    for i, line in enumerate(raw):
        if not line.endswith((b'\n', b'\r')) and i == len(raw) - 1:
            break
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            raise ValueError('Malformed checkpoint line; refusing recovery.') from None
        records.append(row)
    accepted = []
    pos = 0
    complete = 0
    for h in histories:
        if pos == len(records):
            break
        batch = records[pos:pos + len(h['days'])]
        for row, d in zip(batch, h['days']):
            expected = (h['subject_id'], h['hadm_id'], d['cutoff'], d['hospital_day'], model, variant)
            actual = tuple(row.get(k) for k in ('subject_id', 'hadm_id', 'cutoff', 'hospital_day', 'memory_model', 'input_variant'))
            context = row.get('context')
            if (actual != expected or not isinstance(context, str)
                or row.get('context_chars') != len(context)
                or not context.startswith(h['patient_info'] + '\n\n')
                or not context.endswith(variant_text(d['text'], variant))):
                raise ValueError('Checkpoint does not match the ordered input histories; refusing recovery.')
            row.setdefault('summary_fallbacks', 0)
            row.setdefault('summary_fallback_previously_used', False)
        if len(batch) != len(h['days']):
            pos += len(batch)
            break
        accepted.extend(batch)
        pos += len(batch)
        complete += 1
    if pos != len(records):
        raise ValueError('Checkpoint has extra rows; refusing recovery.')
    return accepted, complete


def write_recovered(path, records):
    tmp = path.with_name(path.name + '.recovering')
    with tmp.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def self_test():
    h = {'subject_id': 1, 'hadm_id': 2, 'patient_info': 'Age: 67 years; recorded gender: Unknown',
         'days': [{'hospital_day': i, 'cutoff': f'2150-01-{i:02} 00:00:00',
                   'text': f'Hospital day {i}:\nWBC: {i}.0 K/uL'} for i in range(1, 8)]}
    for v in VARIANTS:
        full = list(iter_contexts(h, 'full_history', FullHistory(), v))
        sliding = list(iter_contexts(h, 'sliding_window', SlidingWindow(3), v))
        for i, (a, b) in enumerate(zip(full, sliding), 1):
            assert f'Hospital day {i}:' in a['context'] and f'Hospital day {i}:' in b['context']
            for j in range(1, 8):
                assert (f'Hospital day {j}:' in a['context']) == (j <= i)
                assert (f'Hospital day {j}:' in b['context']) == (max(1, i-2) <= j <= i)
            assert 'hoi_next_24h' not in a['context']
        assert full[0]['context'] == sliding[0]['context']
    assert len(SlidingWindow(1).days) == 0
    another = dict(h, hadm_id=3, patient_info='Age: 45 years', days=[dict(h['days'][0], text='Second admission only')])
    fresh = next(iter_contexts(another, 'full_history', FullHistory()))
    assert 'Second admission only' in fresh['context'] and 'WBC:' not in fresh['context']
    assert 'WBC: 1.0 K/uL\nWBC: 1.0 K/uL' in variant_text(h['days'][0]['text'], 'repeated')
    try:
        local_url('https://example.org')
    except ValueError:
        pass
    else:
        raise AssertionError('Nonlocal endpoint accepted.')
    # Exercise retry handling without real patient data or network access.
    import io
    class FakeHTTP:
        def __init__(self, responses):
            self.responses = iter(responses)
            self.payloads = []
        def open(self, req, timeout):
            self.payloads.append(json.loads(req.data))
            return io.BytesIO(json.dumps(next(self.responses)).encode())
    def response(text, reason='stop', out=10):
        return {'response': text, 'done': True, 'done_reason': reason,
                'prompt_eval_count': 20, 'eval_count': out}
    summarizer = LocalSummary('http://127.0.0.1:11434', 'llama3.2:3b')
    owner = Memory()
    summarizer.http = FakeHTTP([response('Day 1: WBC', 'length', 1024),
                                response('Day 1: WBC 9.0 K/uL')])
    assert summarizer('Synthetic log', 1200, owner) == 'Day 1: WBC 9.0 K/uL'
    assert owner.update_calls == 2 and owner.update_input_tokens == 40 and owner.update_output_tokens == 1034
    assert [p['options']['num_predict'] for p in summarizer.http.payloads] == [1024, 2048]
    owner = Memory()
    summarizer.http = FakeHTTP([response('a' * 100), response('Day 1: WBC 9')])
    assert summarizer('Synthetic log', 40, owner) == 'Day 1: WBC 9'
    assert SUMMARY_COMPACT_RETRY in summarizer.http.payloads[1]['prompt']
    for replies, expected_calls in [
        ([response('I cannot provide medical advice.')], 1),
        ([response('')], 1),
        ([response('partial', 'length'), response('partial', 'length')], 2),
        ([response('a' * 100), response('b' * 100)], 2),
    ]:
        owner = Memory()
        summarizer.http = FakeHTTP(replies)
        try:
            summarizer('Synthetic log', 40, owner)
        except RuntimeError:
            assert owner.update_calls == expected_calls
        else:
            raise AssertionError('Invalid summary accepted.')
    fallback = extractive_core('Hospital day 1:\nWBC: 9.0 K/uL\nGlucose: 100 mg/dL', 38)
    assert fallback == 'Hospital day 1: | WBC: 9.0 K/uL'
    assert len(fallback.encode('utf-8')) <= 38
    assert extractive_core('Hospital day 1: | WBC: 9.0 K/uL', 80) == fallback
    # Interrupted synthetic checkpoint: retain first admission, discard partial second.
    h2 = dict(h, hadm_id=4)
    rows = list(iter_contexts(h, 'full_history', FullHistory()))
    rows2 = list(iter_contexts(h2, 'full_history', FullHistory()))
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory) / 'checkpoint.jsonl'
        write_recovered(p, rows + rows2[:2])
        with p.open('ab') as f:
            f.write(b'{torn')
        recovered, n = recover_prefix(p, [h, h2], 'full_history', 'original')
        assert n == 1 and recovered == rows
        write_recovered(p, recovered)
        assert recover_prefix(p, [h, h2], 'full_history', 'original') == (rows, 1)
        try:
            recover_prefix(p, [h2, h], 'full_history', 'original')
        except ValueError:
            pass
        else:
            raise AssertionError('Mismatched checkpoint accepted.')
    # V6 concurrency: force worker 2 to finish before worker 1, but commit
    # in original order and never share a memory object across admissions.
    from threading import Barrier, Lock
    barrier = Barrier(2, timeout=5)
    second_done = Event()
    finish_order = []
    lock = Lock()
    def test_job(history, stop):
        barrier.wait()
        result = admission_batch(history, 'full_history', 'original',
                                 lambda name: FullHistory(), stop)
        if history['hadm_id'] == h['hadm_id']:
            assert second_done.wait(5)
        with lock:
            finish_order.append(history['hadm_id'])
        if history['hadm_id'] == h2['hadm_id']:
            second_done.set()
        return result
    batches = list(ordered_batches([h, h2], test_job, 2))
    assert finish_order == [h2['hadm_id'], h['hadm_id']]
    assert [[r['context'] for r in b] for b in batches] == [[r['context'] for r in b] for b in (rows, rows2)]
    assert [b[0]['hadm_id'] for b in batches] == [h['hadm_id'], h2['hadm_id']]
    # Failure in an earlier admission cannot commit a later completed batch.
    def failing_job(history, stop):
        if history['hadm_id'] == h2['hadm_id']:
            raise RuntimeError('synthetic failure')
        return admission_batch(history, 'full_history', 'original', lambda name: FullHistory(), stop)
    with closing(ordered_batches([h, h2], failing_job, 2)) as gen:
        assert next(gen)[0]['hadm_id'] == h['hadm_id']
        try:
            next(gen)
        except RuntimeError as e:
            assert str(e) == 'synthetic failure'
        else:
            raise AssertionError('Worker failure swallowed.')
    assert compatible_settings({'script_version': '5', 'window': 3}, {'script_version': '6', 'window': 3})
    assert not compatible_settings({'script_version': '5', 'window': 4}, {'script_version': '6', 'window': 3})
    # Fake Letta blocks: fast mode may skip GET only on an exact confirmation.
    from types import SimpleNamespace as NS
    class FakeBlocks:
        def __init__(self, confirm=True):
            self.value = ''; self.reads = 0; self.confirm = confirm
        def update(self, id, value):
            self.value = value
            return NS(value=value) if self.confirm else NS()
        def retrieve(self, id):
            self.reads += 1
            return NS(value=self.value)
    def fake_letta(fast, verify=False, confirm=True):
        blocks = FakeBlocks(confirm)
        m = object.__new__(LettaMemory)
        Memory.__init__(m)
        m.core = ''; m.latest = ''; m.archived = 0; m.summary_fallbacks = 0
        m.core_bytes = 1200; m.top_k = 3; m.fast_core_read = fast
        m.verify_core_readback = verify; m.update_confirmed = False
        m.agent = NS(id='synthetic'); m.block = NS(id='block')
        m.summarize = lambda text, limit, owner: text.strip()
        m.client = NS(blocks=blocks, agents=NS(passages=NS(create=lambda **kw: None, search=lambda **kw: [])))
        m.update('Day 1: WBC 9.0 K/uL')
        m.update('Day 2: WBC 10.0 K/uL')
        return m, blocks
    slow, sb = fake_letta(False)
    fast, fb = fake_letta(True)
    fallback_read, rb = fake_letta(True, confirm=False)
    verify, vb = fake_letta(False, verify=True)
    assert slow.context() == fast.context() == fallback_read.context() == verify.context()
    assert (sb.reads, fb.reads, rb.reads, vb.reads) == (1, 0, 1, 1)
    mismatch, mb = fake_letta(False, verify=True)
    mb.value = 'unexpected value'
    try:
        mismatch.context()
    except RuntimeError:
        pass
    else:
        raise AssertionError('Mismatch accepted in verification mode.')
    # OptMem adapter tests, mocked upstream output (no executable or LLM needed).
    notes = list(optmem_entries('Hospital day 1:\n' + '\n'.join(['WBC: 9.0 K/uL'] * 30)))
    assert len(notes) > 1 and all(len(n.encode()) <= 280 for n in notes)
    assert sum(n.count('WBC: 9.0 K/uL') for n in notes) == 30
    assert list(optmem_entries('Hospital day 1: | WBC: 9.0 K/uL')) == ['Hospital day 1: | WBC: 9.0 K/uL']
    assert optmem_records(' #0 2026-11-26 Hospital day 1: | WBC: 9.0 K/uL\n #0-1 Hospital day 2: | WBC: 10.0 K/uL') == ['Hospital day 1: | WBC: 9.0 K/uL', 'Hospital day 2: | WBC: 10.0 K/uL']
    opt = OptMemMemory.__new__(OptMemMemory)
    Memory.__init__(opt); opt.summary_fallbacks = 0; opt.latest = 'Hospital day 3: WBC: 11.0 K/uL'
    def reject(text, limit, owner):
        raise SummaryRejected('synthetic rejection')
    opt.summarize = reject
    calls = []
    def fake_run(*args):
        calls.append(args)
        return 'Nothing left to compress.' if args[0] == 'nap' else '#0-1 Hospital day 2: | WBC: 10.0 K/uL\nYou are awake.'
    opt.run = fake_run
    opt.settle('Compress memories #0-1 into one line of at most 280 bytes.\n #0 2026-11-26 Hospital day 1: | WBC: 9.0 K/uL\n #1 2026-11-26 Hospital day 2: | WBC: 10.0 K/uL\nRun: memo nap 0-1')
    assert calls[0] == ('nap','0-1','Hospital day 2: | WBC: 10.0 K/uL') and opt.summary_fallbacks == 1
    assert opt.context().endswith(opt.latest) and '2026-11-26' not in opt.context()
    # Mem0 concurrency tests: fake SDK with real thread-affine SQLite handles.
    import sqlite3
    from threading import get_ident
    created = []
    closed = []
    test_args = NS(workers=2, top_k=3, mem0_infer=False)
    overlap = Barrier(2, timeout=5)
    class FakeMem0:
        def __init__(self, directory, synchronize=False, fail=False):
            self.thread = get_ident()
            self.history = sqlite3.connect(directory / 'history.db')
            self.qdrant = sqlite3.connect(directory / 'vector.db')
            self.vector_store = NS(client=NS(close=self.close_vector))
            self.records = {}
            self.synchronize, self.fail = synchronize, fail
            self.first = True
            created.append((directory, self.thread))
        def check(self):
            assert self.thread == get_ident()
            self.history.execute('SELECT 1')
            self.qdrant.execute('SELECT 1')
        def add(self, text, user_id, infer):
            self.check()
            assert not infer
            if self.first and self.synchronize:
                self.first = False
                overlap.wait()
            if self.fail:
                raise RuntimeError('synthetic Mem0 failure')
            self.records.setdefault(user_id, []).append(text)
        def search(self, query, filters, top_k, rerank):
            self.check()
            assert not rerank
            return {'results': [{'memory': r} for r in self.records[filters['user_id']][-top_k:]]}
        def delete_all(self, user_id):
            self.check()
            self.records.pop(user_id, None)
        def close(self):
            self.check()
            self.history.close()
        def close_vector(self):
            assert self.thread == get_ident()
            assert not self.records
            self.qdrant.close()
            closed.append(self.thread)
    h3 = dict(h2, hadm_id=5, patient_info='Synthetic third admission',
              days=[dict(d, text=f'Hospital day {i}: unique third admission') for i, d in enumerate(h2['days'], 1)])
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        parallel = list(mem0_batches([h, h2, h3], 'original', test_args, work,
                         lambda a, d: FakeMem0(d, synchronize=True)))
        assert len(created) == len(closed) == 2  # reuse workers, not per admission
        assert len({d for d, _ in created}) == len({t for _, t in created}) == 2
        assert [b[0]['hadm_id'] for b in parallel] == [h['hadm_id'], h2['hadm_id'], h3['hadm_id']]
        test_args.workers = 1
        sequential = list(mem0_batches([h, h2, h3], 'original', test_args, work,
                           lambda a, d: FakeMem0(d)))
        assert [[r['context'] for r in b] for b in parallel] == [[r['context'] for r in b] for b in sequential]
        assert all('WBC:' not in r['context'] for r in parallel[2])
        # Recover a complete admission plus a truncated next admission.
        checkpoint = work / 'mem0.partial'
        write_recovered(checkpoint, parallel[0] + parallel[1][:2])
        prior, n = recover_prefix(checkpoint, [h, h2, h3], 'mem0', 'original')
        assert n == 1 and prior == parallel[0]
        test_args.workers = 2
        remaining = list(mem0_batches([h2, h3], 'original', test_args, work,
                         lambda a, d: FakeMem0(d)))
        assert [[r['context'] for r in b] for b in remaining] == [[r['context'] for r in b] for b in parallel[1:]]
        before = len(closed)
        try:
            list(mem0_batches([h, h2], 'original', test_args, work,
                              lambda a, d: FakeMem0(d, fail=True)))
        except RuntimeError as e:
            assert str(e) == 'synthetic Mem0 failure'
        else:
            raise AssertionError('Mem0 worker failure swallowed.')
        assert len(closed) == before + 2
        # Closing a partly consumed generator releases every worker.
        before = len(closed)
        with closing(mem0_batches([h, h2, h3], 'original', test_args, work,
                                  lambda a, d: FakeMem0(d))) as gen:
            assert next(gen)[0]['hadm_id'] == h['hadm_id']
        assert len(closed) == before + 2
    assert compatible_settings({'script_version': '7', 'window': 3}, {'script_version': '8', 'window': 3})
    print('V8 Mem0 tests passed: parallel overlap, worker reuse, isolated SQLite stores, ordered results, resume, failure and cleanup.')
    print('V7 OptMem tests passed: packed entries, merge parser, intact fallback, wake parser.')
    print('V6 tests passed: ordered parallel batches, worker failure, V5 settings compatibility, core readback equivalence and fallback.')
    print('Fallback and interrupted-checkpoint tests passed.')
    print('Mock summary tests passed: retry, byte limit, token accounting, refusals, empty responses, repeated failures.')
    print('Synthetic tests passed: chronological visibility, sliding window, variants, isolation, local endpoint guard.')
    print('External integrations require separate local smoke tests; these tests do not exercise their SDKs.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', type=Path, default=Path('patient_histories'))
    ap.add_argument('--out', type=Path, default=Path('memory_contexts'))
    ap.add_argument('--models', nargs='+', choices=MODELS, default=['full_history', 'sliding_window'])
    ap.add_argument('--variants', nargs='+', choices=VARIANTS, default=['original'])
    ap.add_argument('--max-admissions', type=int, default=0, help='0 = all; otherwise first N, for smoke tests only')
    ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    ap.add_argument('--backend',choices=['vllm','ollama'],default='vllm')
    ap.add_argument('--vllm-url',default='http://127.0.0.1:8000')
    ap.add_argument('--model-revision')
    ap.add_argument('--embedding-url',help='Separate local OpenAI-compatible embedding server root, without /v1')
    ap.add_argument('--llm-model')
    ap.add_argument('--embedding-model', default='nomic-embed-text')
    ap.add_argument('--embedding-dims', type=int, default=768)
    ap.add_argument('--mem0-infer', action='store_true', help='Enable Mem0 LLM fact extraction instead of storing verbatim daily blocks.')
    ap.add_argument('--letta-url', default='http://127.0.0.1:8283')
    ap.add_argument('--letta-model', help='Explicit handle of locally configured Letta LLM, e.g. ollama/llama3.1:8b')
    ap.add_argument('--letta-embedding', help='Explicit handle of locally configured Letta embedder')
    ap.add_argument('--core-bytes', type=int, default=1200)
    ap.add_argument('--optmem-memo', type=Path, help='Path to original OptMem memo Python file')
    ap.add_argument('--wake-lines', type=int, default=8)
    ap.add_argument('--confirm-local-services', action='store_true', help='Confirm external memory services and all their backends are approved and local, with telemetry disabled.')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--write-optmem-synthetic', type=Path, help='Write two fabricated 12-day histories, no real data or services.')
    ap.add_argument('--recover-v4-partial', type=Path, help='Import complete admissions from a V4 Letta partial file, only with identical settings and input.')
    ap.add_argument('--resume', action='store_true', help='Resume a single-configuration Mem0, Letta or OptMem run.')
    ap.add_argument('--workers', type=int, default=1, help='Concurrent independent Mem0, Letta or OptMem admissions; start with 2 on an 8 GB GPU.')
    ap.add_argument('--fast-core-read', action='store_true', help='Skip core GET only if the update response confirms the identical stored value.')
    ap.add_argument('--verify-core-readback', action='store_true', help='Check both update response and GET on every historical update (synthetic validation).')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    if args.write_optmem_synthetic:
        dest = args.write_optmem_synthetic
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / 'patient_histories.jsonl').open('x', encoding='utf-8') as f:
            for j in range(2):
                h = dict(subject_id=j+1, hadm_id=j+1, patient_info=f'Synthetic patient {j+1}; age: {50+j*20}', days=[])
                for i in range(1, 13):
                    h['days'].append(dict(hospital_day=i, cutoff=f'2150-01-{i:02} 00:00:00', text=f'Hospital day {i} (observations available before this cutoff):\nWBC: {8+i+j}.0 K/uL\nCreatinine: 1.{j} mg/dL\nGlucose: {100+i+j} mg/dL\nPlatelets: {200+i} K/uL'))
                f.write(json.dumps(h)+'\n')
        print('Wrote 2 synthetic admissions, 24 contexts.'); return
    args.llm_model = args.llm_model or (GEMMA if args.backend=='vllm' else 'llama3.1:8b')
    if min(args.window, args.top_k, args.core_bytes, args.wake_lines, args.embedding_dims) < 1 or args.max_admissions < 0:
        ap.error('Invalid numerical setting.')
    if len(set(args.models)) != len(args.models) or len(set(args.variants)) != len(args.variants):
        ap.error('Duplicate model or variant.')
    advanced = set(args.models) - {'full_history', 'sliding_window'}
    if advanced and not args.confirm_local_services:
        ap.error('Advanced adapters require --confirm-local-services after verifying local-only backends and data-use approval.')
    identity = None
    if advanced and args.backend=='vllm':
        service = LocalVLLM(args.vllm_url, revision=args.model_revision)
        service.check_model(args.llm_model)
        identity = service.identity
        if 'mem0' in advanced:
            if not args.embedding_url:
                ap.error('Mem0 requires --embedding-url for a separate local embedding service.')
            embedding = LocalVLLM(args.embedding_url)
            embedding.check_model(args.embedding_model)
            identity['embedding_identity'] = embedding.identity
            probe = embedding.request('/v1/embeddings', {'model':args.embedding_model,'input':'Synthetic embedding test'})
            if len(probe['data'][0]['embedding']) != args.embedding_dims:
                ap.error('Embedding dimension differs from --embedding-dims.')
        if args.recover_v4_partial:
            ap.error('Legacy Letta recovery cannot be used with vLLM; generate fresh contexts.')
    if 'letta' in advanced:
        if not args.letta_model or not args.letta_embedding:
            ap.error('Letta requires --letta-model and --letta-embedding with local provider handles.')
        for handle in (args.letta_model, args.letta_embedding):
            if not handle.startswith(('ollama/', 'vllm/', 'lmstudio/')):
                ap.error('Use a locally configured Letta model handle (ollama/, vllm/, lmstudio/).')
            local_model(handle)
    if 'optmem' in advanced and (not args.optmem_memo or not args.optmem_memo.is_file()):
        ap.error('OptMem requires --optmem-memo pointing to the original memo script.')
    source = args.input_dir / 'patient_histories.jsonl'
    if not source.is_file():
        ap.error('Missing patient_histories.jsonl: run build_patient_histories.py first.')
    checkpointed = args.models in (['mem0'], ['letta'], ['optmem']) and len(args.variants) == 1
    if not 1 <= args.workers <= 4:
        ap.error('--workers must be between 1 and 4.')
    if args.workers != 1 and not checkpointed:
        ap.error('Parallel workers are supported only for one Mem0, Letta or OptMem variant per run.')
    if (args.fast_core_read or args.verify_core_readback) and 'letta' not in advanced:
        ap.error('Core read optimization is only for Letta.')
    if args.fast_core_read and args.verify_core_readback:
        ap.error('Choose fast read or verification, not both.')
    if (args.resume or args.recover_v4_partial) and not checkpointed:
        ap.error('Recovery is supported for one Mem0, Letta or OptMem variant per run only.')
    if args.recover_v4_partial and args.models != ['letta']:
        ap.error('V4 partial recovery is only for Letta.')
    if args.resume and args.recover_v4_partial:
        ap.error('Choose either --resume or --recover-v4-partial.')
    if args.recover_v4_partial and not args.recover_v4_partial.is_file():
        ap.error('V4 partial file not found.')
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        ap.error('Output directory not empty. Choose a fresh --out directory.')
    histories = list(read_histories(source))
    if args.max_admissions:
        histories = histories[:args.max_admissions]
    if not histories:
        ap.error('No admissions selected.')
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ('input_dir', 'out', 'optmem_memo', 'resume', 'recover_v4_partial', 'workers', 'fast_core_read', 'verify_core_readback', 'write_optmem_synthetic')}
    config['optmem_memo'] = str(args.optmem_memo) if args.optmem_memo else None
    config['history_sha256'] = file_hash(source)
    config['script_version'] = '8'
    if identity is not None:
        config['model_identity'] = identity
    if args.backend == 'ollama':
        for k in ('backend','vllm_url','model_revision','embedding_url'):
            config.pop(k,None)
    if 'optmem' in advanced:
        config['optmem_memo_sha256'] = file_hash(args.optmem_memo)
        config['optmem_entry_policy'] = 'Pack complete observations within one hospital day into 280 UTF-8-byte notes; wake only; current day verbatim.'
        config['optmem_fallback_policy'] = 'On SummaryRejected only, copy most recent intact merge input record; count fallbacks.'
    if advanced & {'letta', 'optmem'}:
        config['summary_prompt_template'] = SUMMARY_PROMPT
        config['summary_generation_limits'] = list(SUMMARY_GENERATION_LIMITS)
        config['summary_compact_retry_instruction'] = SUMMARY_COMPACT_RETRY
        config['summary_validation'] = ('V4 generation and retry unchanged; Letta falls back to intact preceding-day observations on rejected summaries; OptMem remains fail-closed. All generation attempts counted.' if 'optmem' not in advanced else 'Generation and retry unchanged; OptMem uses intact latest merge input on rejected summary. All generation attempts counted.')
    config_path = args.out / 'memory_config.json'
    recovered = []
    recovered_n = 0
    if args.resume:
        saved = json.loads(config_path.read_text(encoding='utf-8'))
        if not compatible_settings(saved['run_settings'], config):
            ap.error('Saved settings or history input differ from the current run.')
        config_record = saved
        if saved['run_settings']['script_version'] == '5':
            config_record['upgraded_from_v5'] = True
        config_record.update(config)
        config_record['run_settings'] = config
    else:
        config_record = dict(config, run_settings=config)
        if args.recover_v4_partial:
            recovered, recovered_n = recover_prefix(args.recover_v4_partial, histories, 'letta', args.variants[0])
            config_record['v4_recovery'] = {'source_file': args.recover_v4_partial.name,
                'source_sha256': file_hash(args.recover_v4_partial), 'admissions': recovered_n,
                'contexts': len(recovered), 'settings_verified': False,
                'note': 'V4 had no saved configuration on failure; operator must confirm identical original settings. Keys and current observation verified against input.'}
    # Runtime-only options may change at resume; record each session and the
    # range of newly committed records. Recovered timing belongs to older runs.
    core_mode = ('verify' if args.verify_core_readback else
                 'fast_if_confirmed' if args.fast_core_read else 'readback')
    session = {'started_at': datetime.now().astimezone().isoformat(),
               'workers': args.workers, 'core_read_mode': core_mode,
               'configurations': [], 'status': 'running'}
    config_record.setdefault('runtime_sessions', []).append(session)
    save_config(config_path, config_record)
    counts = []
    # Store temporary memory databases in the same approved workspace, not system temp.
    with tempfile.TemporaryDirectory(prefix='memory-work-', dir=args.out) as work:
        work = Path(work)
        def factory(name):
            if name == 'full_history': return FullHistory()
            if name == 'sliding_window': return SlidingWindow(args.window)
            if name == 'optmem': return OptMemMemory(args.optmem_memo, make_summary(args), work, args.wake_lines)
            raise ValueError(name)
        try:
            for name in args.models:
                for variant in args.variants:
                    n = rows = chars = fallbacks = affected = 0
                    path = args.out / f'{name}__{variant}.jsonl'
                    partial = path.with_suffix('.jsonl.partial')
                    if args.resume:
                        if partial.exists() and path.exists():
                            raise ValueError('Both final and partial files exist; inspect before resuming.')
                        prior = partial if partial.exists() else path
                        if prior.exists():
                            recovered, recovered_n = recover_prefix(prior, histories, name, variant)
                        elif config_record.get('v4_recovery', {}).get('contexts', 0):
                            raise ValueError('Recovered V4 checkpoint missing; refusing to lose prior work.')
                    if recovered:
                        n = recovered_n
                        rows = len(recovered)
                        chars = sum(r['context_chars'] for r in recovered)
                        fallbacks = sum(r['summary_fallbacks'] for r in recovered)
                        affected = sum(bool(r['summary_fallback_previously_used']) for r in recovered)
                        print(f'Recovered {n} complete admissions, {rows} contexts.', flush=True)
                    start_n, start_rows = n, rows
                    started = time.perf_counter()
                    phase = {'memory_model': name, 'input_variant': variant,
                             'starting_admissions': n, 'starting_contexts': rows,
                             'committed_admissions': n, 'committed_contexts': rows,
                             'status': 'running'}
                    session['configurations'].append(phase)
                    save_config(config_path, config_record)
                    if path.exists():
                        if n != len(histories):
                            raise ValueError('Final output is incomplete; refusing to overwrite.')
                    else:
                        write_recovered(partial, recovered)
                        if name == 'letta':
                            def job(h, stop):
                                return letta_batch(h, variant, args, stop)
                            batches = ordered_batches(histories[n:], job, args.workers)
                        elif name == 'mem0':
                            batches = mem0_batches(histories[n:], variant, args, work)
                        elif name == 'optmem':
                            def job(h, stop):
                                return admission_batch(h, name, variant, factory, stop)
                            batches = ordered_batches(histories[n:], job, args.workers)
                        else:
                            batches = (admission_batch(h, name, variant, factory) for h in histories[n:])
                        try:
                            with partial.open('a', encoding='utf-8') as f, closing(batches):
                                for batch in batches:
                                    # Only the main thread commits, in input order, after cleanup.
                                    for row in batch:
                                        if name in ('mem0', 'letta', 'optmem'):
                                            row['runtime_workers'] = args.workers
                                        if name == 'letta':
                                            row['runtime_core_read_mode'] = core_mode
                                        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                                    f.flush()
                                    os.fsync(f.fileno())
                                    n += 1
                                    rows += len(batch)
                                    chars += sum(row['context_chars'] for row in batch)
                                    fallbacks += sum(row['summary_fallbacks'] for row in batch)
                                    affected += sum(int(row['summary_fallback_previously_used']) for row in batch)
                                    if n % 10 == 0 or n == len(histories):
                                        elapsed = max(time.perf_counter() - started, 1e-9)
                                        rate = (rows - start_rows) / elapsed
                                        print(f'{name}/{variant}: {n} admissions, {rows} contexts | '
                                              f'{rate:.2f} new contexts/s | {elapsed:.1f}s this phase', flush=True)
                        except BaseException:
                            phase.update(status='interrupted', committed_admissions=n, committed_contexts=rows,
                                         wall_seconds=round(time.perf_counter() - started, 3))
                            save_config(config_path, config_record)
                            raise
                        if not rows:
                            raise ValueError('No prediction contexts generated.')
                        partial.rename(path)
                    elapsed = time.perf_counter() - started
                    phase.update(status='complete', committed_admissions=n, committed_contexts=rows,
                                 wall_seconds=round(elapsed, 3), new_contexts=rows-start_rows,
                                 new_admissions=n-start_n,
                                 new_contexts_per_second=round((rows-start_rows)/max(elapsed, 1e-9), 6))
                    save_config(config_path, config_record)
                    counts.append({'memory_model': name, 'input_variant': variant, 'admissions': n,
                                   'prediction_rows': rows, 'avg_context_chars': round(chars / rows, 2),
                                   'summary_fallbacks': fallbacks, 'contexts_after_fallback': affected,
                                   'workers_this_phase': args.workers if name in ('mem0', 'letta', 'optmem') else 1,
                                   'new_contexts_this_phase': rows-start_rows,
                                   'wall_seconds_this_phase': phase['wall_seconds'],
                                   'new_contexts_per_second': phase['new_contexts_per_second']})
                    print(f'{name}/{variant}: {rows} contexts saved.', flush=True)
        except BaseException:
            session['status'] = 'interrupted'
            save_config(config_path, config_record)
            raise
    with (args.out / 'context_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0])); w.writeheader(); w.writerows(counts)
    session['status'] = 'complete'
    save_config(config_path, config_record)
    print(f'Finished. Output: {args.out.resolve()}')


if __name__ == '__main__':
    main()