# Quickstart

ANCHOR is a standalone application: run every command from the repository
root. Start with [Develop locally](#develop-locally) for the trial; cloud
deployment is optional.

- **Deployers** run `make onboard` once to deploy the voice app to Google Cloud (Cloud Run behind IAP, Cloud SQL, Memory Bank, and computer infrastructure) and register Google and GitHub OAuth apps.
- **Users** sign in, connect their apps in Settings, and talk to it. Each user's computer is created on first use.

In this doc:

- [Prerequisites](#prerequisites)
- [1. Deploy](#1-deploy)
- [2. Use it](#2-use-it)
- [Develop locally](#develop-locally)
- [Deploy details](#deploy-details)
- [Run as a coding agent](#run-as-a-coding-agent)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)

## Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npm`
- [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) (`gcloud auth login` and `gcloud auth application-default login`) on a billing-enabled project with access to `LIVE_MODEL` and your chosen harness models (`claude` on Vertex AI, `antigravity` on Gemini)
- Terraform
- Optional: Docker (`make docker` and `docker` computer provider)

## 1. Deploy

```bash
make onboard
```

`make onboard` (`PROJECT=<id>` skips the project prompt; `DRY_RUN=1` previews without changes):

1. Installs dependencies, writes `.env` from [`.env.example`](../.env.example), and checks ADC.
2. Registers Google and GitHub apps, each skippable ([Connected apps](connected-apps.md)).
3. Runs `terraform apply` ([`terraform/README.md`](../terraform/README.md)), enabling Workspace and MCP APIs (`enable_workspace_apis`).
4. Builds and pushes the computer image ([`sandbox/Dockerfile`](../sandbox/Dockerfile)) with Cloud Build if not already in the registry.
5. Deploys the app ([`scripts/deploy.py`](../scripts/deploy.py)).

To grant access to other users, set `iap_users` in `terraform/terraform.tfvars` (from [`prod.tfvars.example`](../terraform/prod.tfvars.example)) and run `make deploy`.

> [!WARNING]
> **Billable resources.** Provisions one always-on Cloud Run instance, Cloud SQL (`enable_cloud_sql`), Cloud NAT, and per-user GCE VMs ([Your computer: when it runs](computer.md#when-it-runs)) with 50 GB disks (~$5/mo), plus model token usage. Run `make destroy` (`PURGE=1` to delete user home disks) to tear everything down.

## 2. Use it

Open the service URL, sign in, and tap **Live**:

1. Connect Google and GitHub in **Settings → Apps**.
2. Try *"What's on my calendar today?"*, *"Fix the failing test in voice-agent-playground."*, or *"Plan me a three-day trip to Lisbon next month."*

Coding work runs in multi-turn threads grouped on Home (`Needs you`, `Running`, `Recent`) and under projects in the menu (☰). Gated thread actions pause at `awaiting_approval`, code branches push only on `publish_thread`, and thread deliverables can save to Google Drive. Everyday Gemini tasks use the direct tools described below; locally generated files appear as downloads. See [Your computer](computer.md).

On first use, ANCHOR offers an optional personalization questionnaire. Answers
set individual preferences, not a diagnosis or support level. Choose
**Personalize** to change them; **Not now** skips it until the next page load.
Preferences are stored in ANCHOR's user settings. In the local trial all users
share the local identity, so the settings are not separated by Google account.
The speaking pause applies to the next Live session. For an unlimited pause,
select **Manual speaking turn** before starting Live, then **Start speaking**
and **I'm ready**. **Hold** pauses the microphone and audio instead.

In **Settings → Adaptation**, you can opt in to browser-based speech detection
that increases the wait when you resume after a pause. The selected speaking
pause is the minimum configured wait (2 seconds if you have not selected one).
The adjusted wait is kept only for the current Live session. Detection can
mistake speech or noise, so it cannot guarantee an exact minimum. The setting
applies to the next Live session and is ignored for manual speaking turns.
The local trial shares settings between people using the same local app.

Choose **Settings → Voice** to save a voice and hear a short preview. The
choice applies to the next Live session and is shared in the local trial.
The preview uses Gemini text-to-speech and may sound different from Live;
the preview phrase is sent to Gemini. Hold or end Live before previewing.

### Everyday agent tasks with Gemini

ANCHOR uses Gemini directly for research, planning, explanations, drafting,
uploaded documents, and downloadable Word or Excel files. These tasks do not
need Antigravity, Docker, or a coding computer. For current facts and places,
ANCHOR uses Google Search or Maps grounding and displays source cards.
Queries are sent to Gemini and the relevant grounding service; requested app
data is sent to Gemini when ANCHOR uses it to complete your task.

See **Settings → Agents** for the available specialists and their roles.
For research, ANCHOR can use a research specialist. For event and activity
planning, preparation and any needed research run in parallel; planning then
uses their results and a review specialist checks the plan. ANCHOR combines the
results and can offer one step at a time. Specialists only research and suggest
plans; they do not make bookings or change apps. The request and relevant
preferences are sent to Gemini and, for research, Google Search. Additional
Gemini and Search calls can increase usage costs. Research cards display
headings, lists, and source links to make findings easier to scan. ANCHOR
should identify relevant unverified details; check important claims against
the sources.

Try **"Research ways to organize a study session and create a short Word
document"** or **"Read my recent emails and Google Tasks, then help me choose
one next step."** Google app requests still require a connected account and
the relevant permissions. Email and task changes require on-screen approval.
Gemini can make mistakes; review its findings and any generated document.

Say **"clear the screen"** to clear the current display and discard this Live
session's pending task and email reviews, uploaded document, and temporary
downloads. This does not delete saved Google data or conversation history.
To discard just one review instead, say for example **"discard the task draft
Budget"** or **"discard the email draft with subject Meeting"**. If multiple
reviews match, ANCHOR asks which one.

Settings shows **Everyday assistant — Gemini**. The advanced coding runtime
selector is not shown. Repository edits, command execution, and tests still
require an installed coding harness and a working computer provider,
configured separately using `CODING_HARNESS` and `COMPUTER_PROVIDER`.
The local `host` provider uses a Unix shell; it is not a native Windows coding
runtime. Configuring a runtime does not install or authenticate it.

> [!NOTE]
> Browsers require `https://` or `localhost` for microphone access.

## Develop locally

Install Python 3.11–3.13, [`uv`](https://docs.astral.sh/uv/), and Node.js 20+.
Terraform, Docker, and a coding harness are not needed for everyday Gemini
tasks.

From the repository root:

```powershell
uv sync --frozen
npm --prefix web ci
npm --prefix web run build
```

On a new checkout only, run `Copy-Item .env.example .env`. Keep your existing
`.env` if one is already configured. Set `GOOGLE_CLOUD_PROJECT` in it, and
authenticate Google Cloud using `gcloud auth application-default login`.
See [Configuration](configuration.md) for the model and location settings.
Google app connections additionally need OAuth configuration described
below; Cloud credentials alone do not grant Gmail or Tasks access.

```powershell
uv run uvicorn app.fast_api_app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Rebuild the frontend after changing the UI.
To enable frontend hot reload, run `npm --prefix web run dev` in another
terminal and use <http://127.0.0.1:3000>.

On systems with `make` and a Unix shell, the existing combined development
command is also available:

```bash
make dev
```

Runs the UI on <http://127.0.0.1:3000> and API on :8000 using `.env` and the local `host` provider ([Your computer: where it runs](computer.md#where-it-runs)). `make docker` runs the production container on <http://127.0.0.1:8080>.

### Local document trial

Upload a document using **Document**, then select **Read** and **Read from
upload** to open its extracted text, without starting Live. If no document is
uploaded yet, **Read from upload** lets you choose one. Alternatively, select
**Input text** and choose **Prepare text**.
Use **Read / replay**, **Previous**, and **Next** to read short parts.
The current part is outlined while audio is being prepared or played. The
sentence being spoken is highlighted; word-by-word timing is not available.
There may be a short pause while each sentence is prepared. Automatic
advance and its pause are optional. **Stop** interrupts reading. The existing
**Speech speed** setting also applies to reading audio. Put Live on **Hold** or
end the Live session before using read-aloud to avoid competing audio and
microphone feedback.

Use **Reading appearance** to adjust the amount shown, font, size, spacing, and
theme. The reader starts with a dark theme; paper and cream are also available.
A long sentence may be split into parts to fit the speech service.
Continuous reading starts only when you choose **Read / replay**.
Select a
word in the displayed part (or type one) and choose **Define**. Gemini
generates the definition and can make mistakes. The selected part is sent to
Gemini for speech and the selected word for a definition when those actions
are chosen. Reading an image or scanned PDF may also send it to Gemini for
transcription. Text and appearance settings stay in the
reading space only until it is cleared, closed, or the tab reloads. **Clear
reading text** does not remove conversation history or uploaded documents;
use the document **Remove** control for the latter.

The reader extracts text from TXT and DOCX locally and reads PDF text layers.
Gemini transcribes uploaded images and PDF pages without a text layer; verify
the transcription against the original. PDF reading order, tables, and images
on pages with text may be incomplete. Blank pages are omitted. The reader
supports up to 100 PDF pages, including up to 10 pages requiring transcription,
and up to 300,000 text characters; it reports an error instead of truncating.
Gmail import is not yet supported. This is local-trial only.

During a Live session, **Mute** stops sending microphone audio without stopping
ANCHOR's replies. **Hold** pauses both. Use **Speech speed** to choose slower
or normal playback; changes apply to new audio. Slower playback also lowers
the voice pitch.

Choose **Document** or upload from the reading space, then select one PDF,
PNG, JPEG, WebP, UTF-8 text, or DOCX file (maximum 10 MB). During Live, ask
about the uploaded document by voice. A new upload replaces the previous document. DOCX
processing includes body text and tables, not embedded images or headers.

The document is sent to Gemini on Google Cloud for analysis and is kept in
server memory while the browser tab remains open. It expires approximately one
minute after the tab stops renewing it, or immediately when removed or the
server restarts. Conversation and answers may still be stored in the ADK
session database. This trial uses process-local storage and is not enabled for
deployed services. Do not rely on it for confidential data without reviewing
the applicable Google Cloud data policies.

### Local files and Gmail

Ask ANCHOR to create a Word document or Excel workbook. Download links appear
in the Live session. Files are held in server memory for up to one hour, are
lost on server restart, and are not available after the Live session ends.
Excel cells contain text, not executable formulas.

Gmail requires a Google OAuth **Web application** client configured in the
project, the Gmail API enabled, and a Google sign-in in **Settings → Apps**.
Use `http://127.0.0.1:8000/api/v1/auth/google_workspace/callback` as an
authorized redirect URI; add the client ID and secret to the ignored `.env`
as `GOOGLE_OAUTH_CLIENT_ID` and `GOOGLE_OAUTH_CLIENT_SECRET`, then restart the
server. Never paste the secret into chat or commit it. An OAuth consent screen
in testing mode needs the Google account added as a test user. Google may
require app verification or a security assessment before public use.

The existing Google connection requests access to Gmail, Calendar, Drive,
Docs, Sheets, and Slides, not just Gmail. Review the Google consent screen
before granting access. Email content requested by voice is sent to Gemini.
An email ANCHOR prepares appears once on screen with its recipient, subject,
and full body. Its review card offers both **Save draft** and **Send email**;
nothing is saved or sent until you select one. Requests expire after five
minutes. If an action fails or times out, check Gmail's Sent or Drafts folder
before trying again. File creation and the new Gmail tools are local-only.
You can edit an email on its review card, or read it aloud before approving.
For a pending email, ask ANCHOR to revise it by voice; the same review
card updates. If you also typed unsaved changes, choose which version to keep
before saving or sending. To prepare another email, explicitly ask for a
separate one.
For a generated Word document, **Review Word draft** lets you edit, listen,
and explicitly save changes before downloading. Reading a draft sends its text
to Gemini. Put Live on Hold or end it before playing draft audio.

For local Google Tasks creation, enable the Google Tasks API in the OAuth
client's project and grant the new Tasks permission under **Settings → Apps →
Google**. Ask ANCHOR to create a task, then review its title and notes and
select **Create task**. It is added to the default list only after approval.
Ask ANCHOR to revise a pending task by voice; the same review card updates.
Review the latest version before creating it. Ask explicitly for a separate
task if you want another review card.
Task requests expire after five minutes. A requested due date is displayed for
review and added to the task, but Google Tasks stores only the calendar date,
not the time; notifications depend on Google Tasks settings. Creating tasks in
other lists is not supported. If creation cannot be confirmed, check Google
Tasks before retrying.
Ask ANCHOR to list Google Tasks to hear open and completed tasks across lists,
including assigned tasks. Results are paged in groups of up to three; ask for
more to continue. Task identifiers, titles, list names, status, and due dates
are sent to Gemini for the response.
**Tasks** lets you load the Google Tasks list and save one chosen task and next
step in ANCHOR's user settings so you can return to it later. Saving a focus
does not change Google Tasks or set reminders. Choosing **Ask ANCHOR for one
step** sends the saved task and step to Gemini.

To delete a task, select **Delete task** in **Tasks** or ask ANCHOR by voice.
Review the task and list, then select **Confirm delete** or **Cancel**. The
task is deleted in Google Tasks only after confirmation; the review expires
after five minutes. Deleting a task assigned from Google Docs or Chat also
deletes the original there. To remove only the assignment, unassign it in its
original location instead. If deletion cannot be confirmed, check Google
Tasks before retrying. A saved ANCHOR focus is separate and can be cleared
using **Clear focus**.

## Deploy details

```bash
make deploy            # terraform apply, then agents-cli deploy
make deploy DRY_RUN=1  # preview both steps
make computer-image    # build a new computer image and print its tag
make destroy           # delete computers, then terraform resources
```

See [`terraform/README.md`](../terraform/README.md) and the [security model](security-model.md). Set `enable_cloud_sql = false` in `terraform/terraform.tfvars` for throwaway single-user demos (uses ephemeral container SQLite).

## Run as a coding agent

Never block on interactive prompts (`isatty()` is often true in agent shells). Pass `NONINTERACTIVE=1` (or `--no-input` to `scripts/onboard.py` and `scripts/deploy.py`; on by default when `CI` is set):

```bash
make onboard PROJECT=<id> NONINTERACTIVE=1 DRY_RUN=1
make onboard PROJECT=<id> NONINTERACTIVE=1
make deploy DRY_RUN=1
make deploy AUTO_APPROVE=1 NONINTERACTIVE=1
make doctor
```

Non-interactive runs skip GitHub App creation unless its keys are passed ([Connected apps](connected-apps.md#set-up-once-in-make-onboard)).

## Tests

| Command | What it checks |
|---|---|
| `make test` | Offline unit, runnability, and web tests using [`tests/fake_agent_cli.py`](../tests/fake_agent_cli.py) |
| `uv run pytest -m live tests/live` | One real Gemini Live turn (requires GCP) |
| `make lint` | ruff (0.16.8), codespell, ty, mypy, Biome 2.5.10 (pinned binary in `.cache/`), and web typecheck (`make format` applies fixes) |
| `npm --prefix web test` | Web unit tests (vitest) |
| `make eval`, `make eval-sandbox` | System 1 voice evals and System 2 docker computer evals ([Evals](evals.md)) |

## Troubleshooting

| Symptom | Fix |
|---|---|
| Model `404 Not Found` | Check `LIVE_MODEL_LOCATION` (`us-central1`) for `LIVE_MODEL` and `GOOGLE_CLOUD_LOCATION` (`global`) for text models; never change model names to work around location errors. |
| `make dev` address in use | Stop the process on :8000/:3000 or set `API_PORT=` / `WEB_PORT=`. |
| Claude Code web search blocked | Allow `publishers/anthropic/models/<model>:web_search` on `constraints/vertexai.allowedPartnerModelFeatures` for your project (`<model>` is `ANTHROPIC_MODEL`, default `claude-opus-5-5`). |
| Computer or SSH issues | See [Your computer: troubleshooting](computer.md#troubleshooting). |
| Connected app issues | See [Connected apps: troubleshooting](connected-apps.md#troubleshooting). |
| `make destroy` subnet `resourceInUseByAnotherResource` | Direct VPC egress releases `serverless-ipv4-*` addresses 1–2 hours after service deletion; re-run `make destroy` later. |

## Where to go next

- [Your computer](computer.md).
- [Connected apps](connected-apps.md).
- [Architecture](architecture.md).
- [Security model](security-model.md).
- [Configuration](configuration.md).
