# Contributing to ANCHOR

Work from the repository root. See [Quickstart](docs/quickstart.md) for
setup and [AGENTS.md](AGENTS.md) for architecture and development rules.
Use `uv`, Python 3.11–3.13, and Node.js 20+.

## Checks

The standalone CI runs the ANCHOR regression tests, agent/server
runnability checks, frontend tests, and production frontend build.
Run the same backend checks locally:

```powershell
uv run pytest tests/unit/test_anchor_outputs.py tests/unit/test_document_tools.py tests/unit/test_reading.py tests/unit/test_reading_document.py tests/unit/test_patient_speech.py tests/unit/test_preferences_time.py tests/test_runnability.py
npm --prefix web test
npm --prefix web run build
```

The broader original coding-runtime suite is also retained:

```powershell
uv run pytest tests/unit tests/test_runnability.py
```

Some coding-runtime tests require a Unix shell; live tests and evaluations
require Google Cloud access and may incur charges. See [Evals](docs/evals.md).

Python formatting and lint settings live in [pyproject.toml](pyproject.toml);
frontend settings live in [biome.json](biome.json). Run targeted checks on
the files you change. Existing Unix-shell `make` commands remain available.

Keep credentials, uploaded documents, dependencies, build output, and
runtime state out of Git. Preserve explicit approval for Gmail and Google
Tasks changes. Never commit, push, or deploy without an explicit request.
