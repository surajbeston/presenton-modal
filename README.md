# Modal vLLM inference

This project is based on Modal's live `vllm_inference` example and its current low-cold-start vLLM snapshot guidance:

- `https://modal.com/docs/examples/vllm_inference`
- `https://modal.com/docs/examples/lfm_snapshot`

As of April 29, 2026, the baseline example deploys `google/gemma-4-26B-A4B-it` on `H200:1` with vLLM in OpenAI-compatible mode. This repo keeps that model and GPU default, but refactors the server to use Modal memory snapshots plus vLLM sleep mode so scale-from-zero cold starts can be much more aggressive after snapshots are established.

## Files

- `vllm_inference.py`: snapshot-enabled Modal server and local smoke test.
- `client.py`: simple OpenAI-compatible streaming client.
- `pyproject.toml`: local dependencies.

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install the Modal CLI if it is not already on your machine:

```bash
pip install modal
```

Authenticate once:

```bash
modal token new
```

Create a Modal secret for the Hugging Face token that can access the model:

```bash
modal secret create huggingface-secret HF_TOKEN=your_token_here --force
```

## Deploy

```bash
modal deploy vllm_inference.py
```

The app name defaults to `modal-llm-vllm-inference`.

This deployment now uses Modal's experimental server API with `enable_memory_snapshot=True` and GPU snapshots enabled by default.

## Smoke test

This runs the local entrypoint, which boots a remote replica, waits for `/health`, and sends a chat request:

```bash
modal run vllm_inference.py
```

Important: `modal run` creates an ephemeral app, so it does not exercise snapshot restore behavior. Snapshot speedups only show up on a deployed app after a few cold starts.

## Call the deployed endpoint

After deploy, get the URL Modal prints and set:

```bash
export MODAL_BASE_URL="https://your-server-url"
python client.py
```

## Useful overrides

```bash
export FAST_BOOT=true
export GPU_TYPE=H200
export N_GPU=1
export SERVED_MODEL_NAME=llm
export MIN_CONTAINERS=0
export BUFFER_CONTAINERS=0
export SCALEDOWN_WINDOW_SECONDS=60
export GPU_MEMORY_UTILIZATION=0.8
export MAX_NUM_SEQS=100
export SLEEP_LEVEL=1
```

If you want to swap models, update both `MODEL_NAME` and `MODEL_REVISION`.

If you want to keep one warm replica around to avoid scale-to-zero startup entirely, set `MIN_CONTAINERS=1`.

## Cost note

The current docs example uses a full `Gemma 4 26B A4B` deployment on an `H200`. That is not a lightweight test target. If you want the same architecture with a cheaper first deploy or a more realistic path to sub-15-second cold starts, change the model and GPU settings before `modal deploy`.
