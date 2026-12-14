# ANCHOR

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

ANCHOR is a Gemini-powered voice assistant designed around individual
preferences for autistic and dyslexic users. It helps with document reading,
research, planning, email drafts, and Google Tasks.

This is an ANCHOR-only fork of
[google/adk-recipes](https://github.com/google/adk-recipes), based on its
ADK voice-agent recipe. The application lives directly at the repository
root; unrelated recipes, plugins, and collection tooling have been removed.

## Start here

- Setup and trial features: [Quickstart](./docs/quickstart.md)
- Configuration: [Configuration guide](./docs/configuration.md)
- Development: [Contributing](./CONTRIBUTING.md)
- Architecture: [Architecture guide](./docs/architecture.md)

### Run locally

From the repository root, with Python 3.11–3.13, `uv`, and Node.js 20+:

```powershell
uv sync --frozen
npm --prefix web ci
npm --prefix web run build
```

For a new checkout, copy [`.env.example`](./.env.example) to `.env` and
configure your Google Cloud project and credentials as described in the
[quickstart](./docs/quickstart.md#develop-locally). Do not overwrite an
existing `.env`.

```powershell
uv run uvicorn app.fast_api_app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Everyday Gemini tasks do not require
Antigravity or a coding computer.

## Structure

```text
app/             FastAPI backend, Gemini voice agent, tools, and app connections
web/             React and TypeScript interface
config/          Integration, permission, and workspace configuration
workspace_mcp/   Built-in Google Workspace MCP servers
docs/            Setup, architecture, configuration, and feature guides
tests/           Backend regression tests, coding tests, and optional live evals
scripts/         Development, deployment, and evaluation commands
terraform/       Google Cloud deployment infrastructure
sandbox/         Optional coding-computer container and supporting tools
Dockerfile       Production backend and frontend container
pyproject.toml   Python dependencies, packaging, lint, and test settings
uv.lock          Locked Python dependencies
```

[Docker](./Dockerfile) and [Google Cloud deployment](./terraform/README.md)
support remain available. Deployment provisions billable resources; it is
not required for the local trial.

## Capabilities

- Optional personalization for reading, writing, task guidance, and speaking pauses.
- Document reading with highlighting and replay.
- Gemini research and downloadable Word or Excel files.
- Gmail review before sending or saving drafts.
- Google Tasks listing, creation, and confirmed deletion.

Personalization is not a medical assessment. Gemini output can contain
mistakes; review generated content and external actions. Some features are
local-trial only, as described in the quickstart. Keep local credentials,
uploaded documents, and private app data out of Git.

## License

Apache 2.0 — see [LICENSE](./LICENSE).

## Disclaimer

Not an officially supported Google product. Not eligible for the
[Google OSS Vulnerability Rewards Program](https://bughunters.google.com/open-source-security).
Recipes are for demonstration and as starting points, not
production use.
