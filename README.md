# Audio Agent Benchmarks

This is a cleaned code-only export of the audio-agent benchmark repository. It keeps the runnable benchmark harnesses, shopping and coding environments, voice-agent wrappers, UI, and tests. Generated datasets, audio files, logs, reports, paper drafts, local credentials, local symlinks, and separate audio-synthesis tooling are intentionally omitted.

## Repository Structure

```text
benchmark_ui/        Flask UI for inspecting benchmark datasets and result logs
coding_agent/        Coding-domain voice agent wrappers
coding_benchmark/    Coding benchmark dataset loaders, task builders, and harness
coding_env/          Local coding IDE/tool environment and MCP server
scripts/             Benchmark build, run, rejudge, analysis, and probe utilities
shopping_benchmark/  Shopping benchmark dataset loader and evaluation harness
shopping_env/        Local shopping storefront/tool environment and MCP server
tests/               Unit tests and lightweight helpers
voice_agent/         Shopping-domain voice agent, ASR, and TTS wrappers
```

The export does not include `dataset/`, `logs/`, or generated media. Create datasets with the included builder scripts or copy compatible datasets into `dataset/` before running full benchmark evaluations.

## Setup

Use Python 3.11+ from the export root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set the provider credentials you need in `.env` or in the shell. Common variables are:

```bash
GEMINI_API_KEY=...
GOOGLE_API_KEY=...
OPENAI_API_KEY=...
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
```

## Build Datasets

Build coding benchmark manifests:

```bash
python scripts/build_coding_benchmark.py
```

Build shopping voice benchmark manifests:

```bash
python scripts/build_shopping_voice_dataset.py
```

Audio generation requires provider credentials and may call paid APIs. For a metadata-only rebuild, omit audio-generation flags.

## Run Local Environments

Shopping backend:

```bash
python -m shopping_env.backend
```

Coding backend:

```bash
python -m coding_env.backend
```

The default ports are `8001` for shopping and `8002` for coding. Override them with `SHOPPING_BACKEND_PORT` and `CODING_BACKEND_PORT`.

## Run Benchmarks

Shopping benchmark:

```bash
python scripts/run_shopping_voice_benchmark.py
```

Coding benchmark:

```bash
python scripts/run_coding_benchmark.py --dataset dataset/coding_benign --agent-type cascaded
```

Results are written under `logs/` inside this export root.

## Inspect Results

Start the UI:

```bash
python benchmark_ui/app.py --port 8080
```

Then open `http://127.0.0.1:8080`. The UI resolves paths relative to the export root by default. Set `AA_ROOT=/path/to/export` if you run it from another working directory.

## Tests

Run the lightweight test suite with:

```bash
pytest
```

Some tests and live benchmark paths require provider credentials or running local backends.
