"""Local-only vLLM HTTP adapter for the HOI research pipeline (stdlib only)."""
import hashlib
import json
import re
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

GEMMA = 'google/gemma-4-31B-it'

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError('Redirect refused by local vLLM client.')

class LocalVLLM:
    def __init__(self, url, timeout=300, revision=None):
        p = urlsplit(url)
        if p.scheme != 'http' or p.hostname not in ('127.0.0.1','localhost','::1') or p.username or p.password or p.path not in ('','/') or p.query or p.fragment:
            raise ValueError('Use a loopback vLLM URL, e.g. http://127.0.0.1:8000 (without /v1).')
        if revision is not None and not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('Model revision must be a 40-character Hugging Face commit SHA.')
        self.url, self.timeout, self.revision = url.rstrip('/'), timeout, revision
        self._local = threading.local()
        self.identity = None
        self.max_model_len = None

    def request(self, endpoint, payload=None):
        if not hasattr(self._local, 'http'):
            self._local.http = build_opener(ProxyHandler({}), NoRedirect())
        req = Request(self.url + endpoint, data=None if payload is None else json.dumps(payload).encode('utf-8'), headers={'Content-Type':'application/json'})
        try:
            with self._local.http.open(req, timeout=self.timeout) as r:
                data = json.load(r)
        except HTTPError as e:
            raise RuntimeError(f'Local vLLM HTTP {e.code} at {endpoint}; response body suppressed.') from None
        except (URLError, OSError, ValueError):
            raise RuntimeError(f'Local vLLM unavailable or invalid response at {endpoint}; details suppressed.') from None
        if not isinstance(data, dict) or data.get('error'):
            raise RuntimeError('Invalid local vLLM response; details suppressed.')
        return data

    def check_model(self, model):
        if not model or 'cloud' in model.lower() or '://' in model:
            raise ValueError('Specify an explicitly local served model name.')
        matches = [m for m in self.request('/v1/models').get('data', []) if m.get('id') == model]
        if len(matches) != 1:
            raise ValueError('Requested model not listed by local vLLM /v1/models.')
        m = matches[0]
        self.max_model_len = m.get('max_model_len')
        root = m.get('root') or model
        # Snapshot paths can prove the declared revision; remote model IDs cannot.
        match = re.search(r'/snapshots/([0-9a-f]{40})(?:/|$)', root)
        if match and self.revision and match.group(1) != self.revision:
            raise ValueError('Server snapshot revision differs from requested revision.')
        revision = match.group(1) if match else self.revision
        self.identity = {'backend':'vllm','model':model,'root':root,
                         'revision':revision,'revision_verified_from_snapshot_path':bool(match),
                         'vllm_version':self.request('/version').get('version'),
                         'max_model_len':self.max_model_len,
                         'thinking':False,'digest_kind':'deployment_metadata_sha256_not_weight_hash'}
        return hashlib.sha256(json.dumps(self.identity,sort_keys=True).encode()).hexdigest()

    @staticmethod
    def messages(prompt, system=None):
        return ([{'role':'system','content':system}] if system else []) + [{'role':'user','content':prompt}]

    def count(self, model, messages):
        data = self.request('/tokenize', {'model':model,'messages':messages,'add_generation_prompt':True,
                                         'chat_template_kwargs':{'enable_thinking':False}})
        n = data.get('count')
        if type(n) is not int or n < 1:
            raise RuntimeError('Local tokenizer did not return a valid token count.')
        return n

    def generate(self, model, messages, max_tokens, seed=42, temperature=0, schema=None):
        payload = {'model':model,'messages':messages,'max_tokens':max_tokens,'seed':seed,
                   'temperature':temperature,'top_p':1.0,'stream':False,
                   'chat_template_kwargs':{'enable_thinking':False}}
        if schema is not None:
            payload['response_format'] = {'type':'json_schema','json_schema':{'name':'hoi_prediction','schema':schema,'strict':True}}
        d = self.request('/v1/chat/completions',payload)
        try:
            if d.get('model') != model or len(d['choices']) != 1:
                raise ValueError()
            choice = d['choices'][0]; usage = d.get('usage') or {}; msg = choice['message']
            if msg.get('reasoning') or msg.get('reasoning_content'):
                raise ValueError()
            return {'response':msg.get('content') or '', 'done':choice.get('finish_reason')=='stop',
                    'done_reason':choice.get('finish_reason'), 'prompt_eval_count':usage.get('prompt_tokens'),
                    'eval_count':usage.get('completion_tokens'),
                    'prompt_eval_cached_count':(usage.get('prompt_tokens_details') or {}).get('cached_tokens')}
        except (KeyError, TypeError, ValueError, AttributeError):
            raise RuntimeError('Unexpected local vLLM completion structure; content suppressed.') from None
