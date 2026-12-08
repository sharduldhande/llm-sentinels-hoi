# HOI project: Gemma 4 31B on ICE

Replace the seven corresponding Python scripts in your project with the files in this archive. Add `local_vllm.py` alongside them. `test_local_vllm.py` is a synthetic test. Keep the original scripts and all existing Llama results backed up. No raw or patient-level data is included. Use only an approved research environment; confirm ICE is approved for MIMIC-IV. Do not copy restricted data to GitHub. All example prediction files and contexts remain restricted patient-level artifacts.

## 1. Server (terminal 1, allocated H200)

```bash
source ~/scratch/environments/epi_env/bin/activate
export HF_HOME="$HOME/scratch/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1
nvidia-smi
vllm serve google/gemma-4-31B-it \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --tensor-parallel-size 1 --max-model-len 8192 \
  --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --generation-config vllm --disable-log-requests --disable-log-outputs
```

Use a compatible Gemma-4 vLLM build. For reproducibility, download a particular Hugging Face commit and serve its `snapshots/<40-character SHA>` directory instead of the repo ID, adding `--served-model-name google/gemma-4-31B-it`. The adapter records a deployment metadata hash, not a weight checksum, and warns if the revision cannot be verified from the model root. Do not change model/server versions or settings mid-experiment. On shared nodes loopback alone is not an access-control boundary; use an approved isolated allocation and access controls. Disable prompt/output logging and restrict network egress for third-party services. Check `vllm serve --help` if flags differ on your installed version.

## 2. Check the environment (terminal 2, same compute node)

```bash
source ~/scratch/environments/epi_env/bin/activate
cd ~/EPI_Project # change to your actual directory
curl --fail http://127.0.0.1:8000/v1/models
python test_local_vllm.py
python run_predictions.py --self-test
python memory_models.py --self-test
python bootstrap_uncertainty.py --self-test
python temporal_alert_stability.py --self-test
python clinical_score_baseline.py --self-test
```

First run actual inference on fabricated observations:

```bash
python memory_models.py --write-optmem-synthetic synthetic_histories_gemma31b
python memory_models.py --input-dir synthetic_histories_gemma31b \
  --out synthetic_contexts_gemma31b --models full_history sliding_window
python -u run_predictions.py --input-dir synthetic_contexts_gemma31b \
  --out synthetic_predictions_gemma31b --models full_history sliding_window \
  --workers 4 --confirm-local-services
```

Inspect `synthetic_predictions_gemma31b/prediction_summary.csv` and ensure scores are successful. Do not merge the synthetic outputs with actual experiments.

## 3. Recommended first experiment: keep the existing memory contexts

This isolates changing the **prediction LLM**, not rebuilding memory with Gemma. Existing Letta, Mem0 and OptMem memory costs and contexts belong to their original construction runs; report that clearly. No Mem0/Letta service or embedding model is required to predict from saved contexts. If you don't have the saved contexts, generate them separately (section 5).

```bash
# Use your actual folder names. Each input directory must contain the named JSONL.
python -u run_predictions.py --input-dir memory_contexts \
  --models full_history sliding_window --out predictions_baseline_gemma31b \
  --workers 4 --confirm-local-services
python -u run_predictions.py --input-dir memory_mem0 \
  --models mem0 --out predictions_mem0_gemma31b --workers 4 --confirm-local-services
python -u run_predictions.py --input-dir memory_letta_v6 \
  --models letta --out predictions_letta_gemma31b --workers 4 --confirm-local-services
python -u run_predictions.py --input-dir memory_optmem_v8 \
  --models optmem --out predictions_optmem_gemma31b --workers 4 --confirm-local-services
```

Gemma, vLLM, 8192 total tokens, 128 output tokens, temperature 0 and seed 42 are defaults. For a quick test add `--max-admissions 2` and use a different output folder. Resume a partially completed run with the same flags and `--resume`. Never resume a Llama checkpoint with Gemma. If histories exceed the 8192-token limit, they fail explicitly (no truncation). Increase both server `--max-model-len` and client `--num-ctx` for a new run, if memory allows; use the same context limit across comparison arms. Prediction timing excludes the extra `/tokenize` preflight. The legacy `ollama_total_seconds` CSV column is blank for vLLM; token counts come from the API usage field.

## 4. Evaluate original predictions

```bash
python evaluate_models.py --llm-model google/gemma-4-31B-it \
  --predictions-dir predictions_baseline_gemma31b predictions_mem0_gemma31b \
    predictions_letta_gemma31b predictions_optmem_gemma31b \
  --targets patient_histories/prediction_targets.csv \
  --subgroups cleaned_labeled_sql/subgroups.csv \
  --out evaluation_all_memory_gemma31b
```

For stability, use existing `__reformatted.jsonl` and `__repeated.jsonl` for each architecture (or rebuild them), keep each context hash fixed, and run the same prediction command with `--variants reformatted repeated` into fresh separate folders. Run an identical-input rerun of each original context with `--variants original --repeat-start 2 --repeat-seed-mode fixed` into another fresh folder. Combine the original, perturbed and repeated prediction directories using `evaluate_models.py --require-stability-design --llm-model google/gemma-4-31B-it --predictions-dir <all directories> --out evaluation_stability_gemma31b` (shell placeholders must be replaced). Use the same seed, cohort, model version and inference settings. For bootstrap use `bootstrap_uncertainty.py --predictions-dir <all directories>`; for temporal analysis use `temporal_alert_stability.py --predictions-dir <original four directories>`; both default to Gemma model identity and distinct output directories. The clinical score script can be run with `--llm-predictions-dir <original four directories> --llm-model google/gemma-4-31B-it --out evaluation_clinical_score_gemma31b` and `--logistic-predictions evaluation_logistic_regression/logistic_predictions.csv` if available. The raw clinical score is model-independent; bootstrap can reuse the original baseline score CSV or take the new path via `--clinical-predictions`. Figures require the complete original/stability/bootstrap/temporal aggregate files and matching configuration metadata. Run `python generate_figures.py --root . --out figures_gemma31b` when all are ready.

## 5. Optional: rebuild memory using Gemma as well

This is a different experimental question from reusing existing contexts. Full History and Sliding Window do not use an LLM. OptMem and the local Letta summary component can now use Gemma via vLLM. Use the original OptMem memo file from your project (not supplied here). Example on synthetic histories only, replacing the path:

```bash
python -u memory_models.py --input-dir synthetic_histories_gemma31b \
  --models optmem --variants original --out synthetic_optmem_gemma31b \
  --optmem-memo /path/to/original/memo.py --workers 4 --confirm-local-services
```

Mem0 requires an independent locally hosted embedding model with an OpenAI-compatible `/v1/embeddings` API, in addition to the Gemma generation server. Supply `--embedding-url http://127.0.0.1:8001 --embedding-model <exact-served-name> --embedding-dims <matching-dimensions>`. Do not use an external service or accidentally switch the embedding model during comparisons. The updated adapter probes the embedding dimensions and checks the SDK base URLs. Installed SDK versions vary; smoke-test them on synthetic inputs in a network-isolated environment before real data. Gemma itself is not the replacement for an embedding model. If your original Mem0 used `--mem0-infer`, keep that flag only if you intend the same fact-extraction method. Letta requires a separate locally hosted Letta service configured with a local vLLM model handle and separate local embedder handle, using `--letta-url`, `--letta-model` and `--letta-embedding`; handles must exactly match the local service's registered names. Those SDK/service integrations and OptMem's external implementation cannot be live-tested here. Use `--backend ollama` to select original backend explicitly where appropriate. Do not mix generated contexts from these distinct experiments without documenting their provenance.

## Validation and limitations

Python compilation, the original prediction, memory, bootstrap, temporal and clinical self-tests, and the new mocked vLLM tests were run successfully. No actual Gemma weights, GPU, ICE server, Mem0/Letta SDK or patient data were used here. Original training/extraction/history/SQL scripts remain unchanged. `prepare_github.py` is unchanged and not needed for running locally; its allowlist does not automatically include the new helper or output folders. Keep restricted outputs out of GitHub. The study's predictions are research-only, not clinical decisions.
