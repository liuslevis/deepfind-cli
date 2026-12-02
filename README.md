# deepfind-cli

A multi-agent research tool in both Web App and CLI, which can:

- Search (no limit) in Google / Baidu / Xiaohongshu via opencli
- Search BOSS Zhipin jobs via opencli
- Follow up on BOSS Zhipin job chats via opencli
- Watch video in Bilibili and summarize via opencli
- Customize any other cli as agent tool


## Web App Usage

![ui3](./readme/ui-3.png)

![ui4](./readme/ui-4.png)


## CLI Usage

![img3](./readme/screenshot4.png)

```
uv run -m deepfind.cli "Help me do a research on Robotic Hands, give me a TLDR table" --num-agent 1

uv run -m deepfind.cli "Help me summarize nVidia press conference https://www.bilibili.com/video/BV1EhwmzsEqB - What's new?" --num-agent 1

uv run -m deepfind.cli "Help me summarize https://www.bilibili.com/video/BV1tew5zVEDf What Saining Xie point of view in the interview" --num-agent 1 --quiet

uv run -m deepfind.cli "How people think Elon Musk in Xiaohongshu?" --num-agent 2

uv run -m deepfind.cli "Help me search Agent jobs on Boss" --num-agent 1

uv run -m deepfind.cli "help me survey robotics arms industry" --num-agent 3 --long-report-mode --once

uv run -m deepfind.cli --list-tools
```


## Install

Install everything needed for local GPU mode, browser fetch, and Bilibili ASR in one setup step:

```bash
uv sync --extra media --extra browser --extra local-llm
```

Install the local RAG knowledge base dependencies when you need PDF/media
ingestion and hybrid retrieval:

```bash
uv sync --extra rag --extra media
docker compose -f docker/rag/compose.yml up -d
```

On Windows and Linux, the `media` extra installs the CUDA 13.0 builds of PyTorch
and torchaudio from the Aliyun mirror. Other Python packages also use the
Aliyun PyPI mirror. Verify CUDA before starting a long transcription:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Install `opencli` for web search and video download:

```bash
git clone https://github.com/liuslevis/opencli
cd opencli
git checkout add-web-search
# echo 'export PATH="$HOME/.npm-global/bin:$PATH"' >> ~/.zshrc # for mac
npm install -g .
# drag ./extension to chrome extension
```

Install Playwright for `browser_fetch` (renders pages in a real Chrome to handle JS/cookies):

```bash
uv sync --extra browser
playwright install
```

When a site still shows a verification page in `browser_fetch`, retry with `headless=false`.
Deepfind keeps a persistent browser profile under `tmp/browser_profile`, so if you manually pass login/captcha once, later fetches can often reuse that session.

Pre-download the ASR model on Windows (PowerShell) to avoid first-run delay:

```bash
hf download Qwen/Qwen3-ASR-1.7B --repo-type model
```

```bash
uv tool install --upgrade bilibili-cli
uv tool install --upgrade xiaohongshu-cli
uv tool install twitter-cli
bili whoami
xhs whoami
twitter whoami
```

## Env

The CLI auto-loads `.env` from the repo root.

```bash
cp .env.example .env
```

Minimal `.env` (DeepSeek is the default remote model):

```bash
DEEPSEEK_API_KEY=...
DEEPSEEK_MODEL_NAME=deepseek-v4-flash
DEEPSEEK_SUB_MODEL_NAME=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

Qwen (DashScope) is still supported. When `DEEPSEEK_API_KEY` is missing, the
default remote model falls back to the first configured provider in this order:
Qwen, GLM, MiniMax, MiMo.

```bash
QWEN_API_KEY=...
QWEN_MODEL_NAME=qwen3-max
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

Optional Xiaomi MiMo remote model:

```bash
MIMO_API_KEY=...
MIMO_MODEL_NAME=mimo-v2.5-pro
MIMO_BASE_URL=https://api.xiaomimimo.com/v1
```

Optional MiniMax remote model:

```bash
MINIMAX_API_KEY=...
MINIMAX_MODEL_NAME=MiniMax-M2.7
MINIMAX_BASE_URL=https://api.minimax.io/v1
```

Optional GLM remote model:

```bash
GLM_API_KEY=...
GLM_MODEL_NAME=glm-5.2
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
```

Local Ollama GPU mode:

```bash
DEEPFIND_LOCAL_BASE_URL=http://127.0.0.1:11434/v1
DEEPFIND_LOCAL_MODEL=qwen3.5:9b
DEEPFIND_LOCAL_API_KEY=ollama
```

Optional:

```bash
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MIMO_BASE_URL=https://api.xiaomimimo.com/v1
MINIMAX_BASE_URL=https://api.minimax.io/v1
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPFIND_LOCAL_MODEL=Qwen/Qwen2.5-7B-Instruct
DEEPFIND_LOCAL_QUANTIZATION=4bit
OPENCLI_BIN=opencli
TWITTER_CLI_BIN=twitter
XHS_CLI_BIN=xhs
BILI_BIN=bili
ASR_MODEL=Qwen/Qwen3-ASR-1.7B
DEEPFIND_VIDEO_DIR=doc/video
DEEPFIND_RAG_DIR=doc
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=investment_kb
DENSE_MODEL=intfloat/multilingual-e5-large
SPARSE_MODEL=Qdrant/bm25
DEEPFIND_TOOL_TIMEOUT=90
GOOGLE_NANO_BANANA_API_KEY=...
GOOGLE_NANO_BANANA_MODEL=gemini-3.1-flash-image-preview
DEEPFIND_IMAGE_DIR=tmp
DEEPFIND_IMAGE_SIZE=2K
```

## Run

```bash
uv run -m deepfind.cli "What's new in Xiaohongshu?" --num-agent 2
uv run -m deepfind.cli "Help me summarize video https://www.bilibili.com/video/BV1tew5zVEDf" --num-agent 1
uv run -m deepfind.cli "same query" --num-agent 2 --quiet
uv run -m deepfind.cli "same query" 
```

### Local RAG knowledge base

Place PDFs under `doc/pdf` and RAG audio or video under `doc/media`.
Downloaded video resources are stored under `doc/video`. Parsed artifacts
are written beside each RAG source file. Set `DEEPFIND_RAG_DIR` when the
knowledge-base root lives outside this repository.

```bash
uv run deepfind rag ingest
uv run deepfind rag sync --prune
uv run deepfind rag search "利率和汇率的关系" --mode hybrid --limit 5
uv run deepfind rag mcp
```

`rag_search` uses the same in-process search service. Search results keep their
`rag://` citations, including PDF page ranges and media time ranges.

Flags:

- `query`: required unless using `--list-tools`
- `--num-agent`: `1..4`
- `--max-iter-per-agent`: default `50`
- `--quiet`: disable formatted progress output
- `--once`: always exit after the first answer
- `--json`: print structured research JSON
- `--long-report-mode`: switch the final lead response from a concise overview to a long-form report
- `--list-tools`: print built-in tool names/descriptions and exit
- `--gpu`: use the local Ollama model configured by `DEEPFIND_LOCAL_BASE_URL` and `DEEPFIND_LOCAL_MODEL`
- `--mimo`: use the Xiaomi MiMo model configured by `MIMO_API_KEY` and `MIMO_MODEL_NAME`
- `--minimax`: use the MiniMax model configured by `MINIMAX_API_KEY` and `MINIMAX_MODEL_NAME`
- `--glm`: use the GLM model configured by `GLM_API_KEY` and `GLM_MODEL_NAME`
- `--deepseek`: use the DeepSeek Responses API model configured by `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL_NAME`

To run with Ollama locally:

```bash
ollama serve
ollama pull qwen3.5:9b
uv run -m deepfind.cli "same query" --gpu
```

`--long-report-mode` is explicit only. It does not auto-detect benchmark tasks, so turn it on when you want a long-form benchmark-style report.

## Chat Mode

When `deepfind` runs in a real terminal, it now stays open after the first answer so
you can continue the conversation with the same multi-agent/tool setup.

```bash
uv run -m deepfind.cli "first question"
```

Follow-up commands:

- Press `Enter` on a blank line to skip it.
- Type `exit` or `quit` to leave the session.
- Use `--once` to force the old one-shot behavior.
- If `GOOGLE_NANO_BANANA_API_KEY` is set, you can ask for an image after a summary and it will be saved under `tmp/`.
- You can also ask for one or more standalone HTML slides after a summary and they will be saved under `tmp/`.

```bash
uv run -m deepfind.cli "first question" --once
```

Example follow-up in chat mode:

```text
Generate a 16:9 cover image from that summary and save it under tmp/
Generate 3 HTML slides from that summary and save them under tmp/
```

## Web App

The repo also includes a local web chat UI under [`web/`](./web) with saved chats,
live run activity, an iPhone-friendly mobile drawer, and a mode switch for
`1 Agent` and `4 Agents`. The composer also includes a single
model button that rotates between `DeepSeek`, `Qwen`, `Mimo`, `Minimax`, `GLM`, and the local `GPU` model
when a compatible NVIDIA GPU is available. `DeepSeek` is selected by default.

Backend:

```bash
uv run deepfind-web --reload
```

### Run the backend in the background

Before starting, run `uv sync` from the repository root and configure `.env`.
The startup scripts bind to `127.0.0.1:62000` by default, save the process ID, and
write logs outside the repository.

On Windows, use PowerShell:

```powershell
.\script\start-deepfind-cli.ps1
```

You can also launch it from Command Prompt:

```batch
script\start-deepfind-cli.cmd
```

On macOS:

```bash
./script/start-deepfind-cli.sh
```

Override the default host or port with environment variables. Only bind to
`0.0.0.0` when other devices on the local network must connect directly; for remote
access, prefer Tailscale Serve (see [DESIGN_IOS.md](DESIGN_IOS.md)):

```bash
DEEPFIND_HOST=0.0.0.0 DEEPFIND_PORT=62001 \
  ./script/start-deepfind-cli.sh
```

Check that the backend is ready at `http://127.0.0.1:62000/api/health`. Windows
stores state and logs under `%LOCALAPPDATA%\DeepFind`; macOS uses
`~/Library/Application Support/DeepFind` and `~/Library/Logs/DeepFind`.

### Restart after updating

After pulling code or changing Python dependencies, run `uv sync` and restart the
backend. A successful health check only confirms that a process is responding;
an existing process continues to use the code that was loaded when it started.
The startup scripts return without changing a running backend unless you pass
`-Restart` on Windows or `--restart` on macOS. Restarting is limited to the PID
recorded by the startup script; it will not terminate an unknown process that
happens to use the same port. For an automatically started service, use the Task
Scheduler or `launchctl` stop/start commands below.

If the UI reports `Connection error`, first restart the backend and inspect
`backend.log` and `backend-error.log` in the platform log directory. Do not
disable TLS certificate verification. Use the
[web E2E regression test](skill/E2E_TEST.md) to verify the browser, authentication,
SSE, and selected model together.

### Start the backend automatically

Before registering the service, run `uv sync` from the repository root and
configure `.env`. These examples start the backend when you sign in. They bind
to `127.0.0.1` so the backend is only reachable from this computer or through
Tailscale Serve; use `0.0.0.0` only if other local network devices must connect
directly.

On Windows, open PowerShell in the repository root:

```powershell
.\script\start-deepfind-cli.ps1 -InstallStartup
```

The Windows sign-in task also configures Tailscale Serve for the backend. Open
the HTTPS URL shown by `tailscale serve status` from another device in your
tailnet. Manual script launches remain local-only unless you pass
`-EnableTailscaleServe`.

Check or remove the Windows task:

```powershell
Get-ScheduledTask -TaskName "DeepFind Web"
Stop-ScheduledTask -TaskName "DeepFind Web"
Unregister-ScheduledTask -TaskName "DeepFind Web" -Confirm:$false
```

On macOS, create a user LaunchAgent from the repository root:

```bash
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs/DeepFind"
repo="$(pwd)"
label="io.github.liuslevis.deepfind-web"
plist="$HOME/Library/LaunchAgents/$label.plist"

cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$label</string>
  <key>ProgramArguments</key>
  <array>
    <string>$repo/.venv/bin/python</string>
    <string>-m</string>
    <string>deepfind.web_api</string>
    <string>--host</string>
    <string>127.0.0.1</string>
    <string>--port</string>
    <string>62000</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$repo</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$HOME/Library/Logs/DeepFind/backend.log</string>
  <key>StandardErrorPath</key>
  <string>$HOME/Library/Logs/DeepFind/backend-error.log</string>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)" "$plist" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$plist"
launchctl kickstart -k "gui/$(id -u)/$label"
```

Check or remove the macOS LaunchAgent:

```bash
launchctl print "gui/$(id -u)/io.github.liuslevis.deepfind-web"
launchctl bootout "gui/$(id -u)" \
  "$HOME/Library/LaunchAgents/io.github.liuslevis.deepfind-web.plist"
rm "$HOME/Library/LaunchAgents/io.github.liuslevis.deepfind-web.plist"
```

After registering either service, open `http://127.0.0.1:62000/api/health` on the
same computer to verify that the backend is ready.

Frontend:

```bash
cd web
npm install
npm run dev
```

Open the Vite URL during development, or run `npm run build` so `deepfind-web` can
serve `web/dist` directly.

If a remote model reports that its API key is missing, check that the `.env`
file the app loads defines it, for example
`DEEPSEEK_API_KEY=...` for the DeepSeek model.

The production shell now includes a web manifest, touch icon, and iPhone Safari
safe-area handling so it works cleanly in Safari and when added to the Home
Screen.

### Access from iPhone (Tailscale Serve)

Prerequisites: Tailscale on the computer and the iPhone, signed in to the same
tailnet, and `DEEPFIND_WEB_TOKEN` set in `.env`.

Keep the backend on `127.0.0.1:62000` and publish it to your tailnet over HTTPS:

```bash
tailscale serve --bg 62000
tailscale serve status   # shows https://<machine>.<tailnet>.ts.net
```

Do not use `tailscale funnel`, which exposes the server to the public internet.
Open the `https://…ts.net` address in Safari and sign in with the token. The web
UI exchanges the token for an HttpOnly session cookie and does not keep the token
in Local Storage. Related settings:

- `DEEPFIND_SESSION_COOKIE_SECURE` (default `1`): set to `0` only when browsers on
  other devices reach the server over plain `http://`.
- `DEEPFIND_TRUSTED_ORIGINS`: comma-separated extra origins allowed to send
  cookie-authenticated `POST`/`PUT`/`DELETE` requests when a proxy rewrites the
  `Host` header.

Chats keep running on the server after you close the page; reopen the chat to
see the result. Use `/?chat=<chat_id>` to open a specific chat.

### iOS app and Share Extension

The [`ios/`](./ios) directory contains a native container app and a Share
Extension that sends shared links and text to DeepFind
(design: [DESIGN_IOS.md](DESIGN_IOS.md)).

The platform-independent logic lives in the `DeepFindKit` Swift package. On
Windows or Linux, run its tests with Docker:

```powershell
docker run --rm -v "${PWD}\ios\DeepFindKit:/pkg" -w /pkg swift:6.0 swift test --scratch-path /tmp/build
```

Building the app requires a Mac with Xcode and [XcodeGen](https://github.com/yonaskolb/XcodeGen):

```bash
brew install xcodegen
cd ios
cp Config/Local.example.xcconfig Config/Local.xcconfig   # fill in team, bundle ID, App Group, keychain group, optional DF_DEFAULT_HOST
(cd DeepFindKit && swift test)
xcodegen generate
xcodebuild test -project DeepFindIOS.xcodeproj -scheme DeepFindIOS \
  -destination 'platform=iOS Simulator,name=iPhone 16'
```

The setup screen prefills `https://<DF_DEFAULT_HOST>:62000`. To serve the tailnet
HTTPS endpoint on that port, run `tailscale serve --bg --https=62000 62000`.

To install on a connected iPhone (a free Personal Team can sign the App Group
and shared keychain, but its profiles expire after 7 days):

```bash
xcodebuild build -project DeepFindIOS.xcodeproj -scheme DeepFindIOS \
  -destination 'id=<device-udid>' -derivedDataPath /tmp/deepfind-ios -allowProvisioningUpdates
xcrun devicectl device install app --device <device-udid> /tmp/deepfind-ios/Build/Products/Debug-iphoneos/DeepFindIOS.app
```

Use `xcrun devicectl list devices` to find the UDID.

Do not commit `ios/Config/Local.xcconfig`, the generated `ios/*.xcodeproj`, or
the `Info.plist` and `.entitlements` files that XcodeGen writes from `project.yml`.

## How It Works

- Lead planner can use tools before task split, usually with a `web_search -> web_fetch` flow on the most promising URLs.
- If a page is blocked or requires JavaScript/cookies, use `browser_fetch` instead of `web_fetch`.
- Sub-agents call local tools such as `web_search`, `web_fetch`, `browser_fetch`, `boss_search`, `boss_detail`, `boss_chatlist`, `boss_send`, `xhs_user_posts`, `xhs_read`, `xhs_read_cmt`, `twitter_search`, `twitter_read`, and `bili_transcribe`.
- Lead synthesis merges worker reports, fills gaps, and can do another `web_search -> web_fetch` (or `browser_fetch`) pass when evidence is weak or conflicting.
- Lead final answer turns the synthesis into the user-facing response, and only uses asset tools for final image/slide requests.

## Video Transcription Tools

`bili_transcribe(bili_id, query)` accepts a Bilibili video URL or `BV...` ID, runs download + ASR if needed,
then returns a query-focused summary. For multipart videos, pass a full URL with `?p=N`; each part uses an
independent cache such as `BV..._p31`. Use `bili_transcribe_full(bili_id)` when you need the full transcript.

`bili_summary(bili_id, title, focus, refresh)` transcribes the video, writes a standalone Markdown document to
`doc/video/bili/<BVID>/text/summary.md`, and returns its absolute path as `data.summary_path`. Pass that path
to `send_kindle` to email the summary. The existing `summary.md` is reused unless you set `refresh: true`.

Setup:

```bash
uv tool install "bilibili-cli[audio]"
# test
bili status
```

Artifacts for Bilibili, YouTube, and Xiaohongshu are grouped by platform and
video ID:

```text
video/
  <bili|youtube|xhs>/
    <video_id>/
      audio/
      video/
      text/
        transcript.txt
        summary.md
```

## Send to Kindle

`send_kindle(file_paths, title, subject, body, to)` emails local documents to your Kindle address over SMTP.
Supported formats: `pdf`, `epub`, `docx`, `doc`, `txt`, `md`, `rtf`, `htm`, `html`, `png`, `jpg`, `mobi`, `azw`
(50 MB total). Set `subject` to `convert` to ask Amazon to convert the document.

Set `title` to control the name your Kindle shows: attachments are sent as `<title>.<ext>`
(`<title>.pdf` for `.txt`/`.md`/`.markdown`), with filename-illegal characters (`<>:"/\|?*`,
control characters, trailing dots/spaces, Windows reserved names such as `CON`) removed.
The renamed copy is staged in a temp directory, so files on disk are never renamed or moved.
When `subject` is omitted, `title` is used as the email subject.

`.txt`, `.md`, and `.markdown` files are rendered to PDF before sending. Pages match the Kindle
gen 8 screen (600x800 px at 167 ppi, i.e. 258.7x344.9 pt) with 10 pt margins and a 9 pt body font,
so text fills the display without zooming. Markdown headings, lists, tables, quotes, code blocks,
and inline emphasis are preserved, and CJK text uses a system Unicode font (falling back to
reportlab's `STSong-Light`). The generated PDF lives in a temp directory and is removed after sending;
the source file is left untouched.

Configure in `.env`:

```bash
KINDLE_EMAIL=your_address@kindle.com
SMTP_HOST=smtp.qq.com
SMTP_PORT=465
SMTP_SSL=true
SMTP_USER=your_email@qq.com
SMTP_PASSWORD=your_smtp_authorization_code
# SMTP_FROM=your_email@qq.com   # optional, defaults to SMTP_USER
```

For QQ Mail, `SMTP_PASSWORD` is the IMAP/SMTP authorization code, not your login password.
Add `SMTP_USER` (or `SMTP_FROM`) to Amazon's **Approved Personal Document E-mail List**, otherwise
Amazon drops the message silently.

## Test

```bash
python3 -m unittest discover -s tests -v
```

## APPENDIX

### Agent Roles

Runtime pipeline for a normal research turn:

1. `lead-plan`
2. `sub-1 .. sub-N`
3. `lead-synthesis`
4. `lead-final`

When a follow-up only asks to reformat the previous answer in chat mode, the app can skip research and run `lead-format` directly.

### Agent Contracts

| Agent | Main task / goal | Tool policy | Output format |
| --- | --- | --- | --- |
| `lead-plan` | Split the latest user request into `N` distinct, evidence-seeking research tasks. It may use the prior conversation for context and can do a light `web_search -> web_fetch` pass before splitting work (use `browser_fetch` when blocked or JS-only). | Tools allowed during planning, but used sparingly. Platform-specific work should stay on matching tools. If the user asks for an image or slides, this stage only plans supporting research, not final asset generation. | JSON array only. Each item is usually a task string, but object items are also accepted when they contain a task-like field such as `task`, `title`, or `summary`. |
| `sub-N` worker | Execute one assigned research task, gather evidence, and report the strongest findings plus open gaps. | Tools allowed. Workers should prefer `web_search -> web_fetch` for broad web research (use `browser_fetch` when blocked or JS-only) and use platform-specific tools for Xiaohongshu, X/Twitter, Bilibili, and BOSS Zhipin. They should not call `gen_img` or `gen_slides` unless the assigned task explicitly asks for the final asset. | JSON only: `{"summary":"","claims":[{"text":"","citations":[],"confidence":"medium"}],"gaps":[]}` |
| `lead-synthesis` | Merge worker reports, identify the strongest evidence, resolve or highlight conflicts, and fill missing gaps with tools when needed. | Tools allowed. It can do another `web_search -> web_fetch` (or `browser_fetch`) pass if worker evidence is incomplete or conflicting. | JSON only: `{"overview_md":"","key_points":[{"text":"","citations":[],"confidence":"medium"}],"disagreements":[],"gaps":[],"next_steps":[]}` |
| `lead-final` | Turn synthesis into the user-facing answer for the latest request. | No new research. Tools are reserved only for final asset creation, and only when the user explicitly asked for it: `gen_img` once for an image, `gen_slides` once for slides. | Markdown. Default mode is a concise answer. With `--long-report-mode`, it switches to thesis-like Markdown in the current language and should include `## Conclusion`. The system appends `## Reference` from collected citations. |
| `lead-format` | Reformat the previous assistant answer for a follow-up such as a table, list, translation, rewrite, or shorter/longer version. | No tools and no new research. It must work only from the prior assistant answer plus the latest user request. | Plain Markdown / text in the requested format. If the previous answer does not contain enough detail, it should say so briefly instead of inventing new content. |

### Structured JSON Output

When you run:

```bash
uv run -m deepfind.cli "same query" --json
```

the CLI prints a structured envelope with this shape:

```json
{
  "version": "research.v1",
  "query": "user query",
  "lead": {
    "overview_md": "final markdown answer",
    "key_points": [
      {
        "text": "synthesized finding",
        "citation_ids": ["c1"],
        "confidence": "high"
      }
    ],
    "disagreements": [],
    "next_steps": []
  },
  "agents": [
    {
      "agent_id": "sub-1",
      "task": "assigned task",
      "summary": "worker summary",
      "claims": [
        {
          "text": "worker finding",
          "citation_ids": ["c1"],
          "confidence": "medium"
        }
      ],
      "gaps": []
    }
  ],
  "citations": [
    {
      "id": "r1",
      "dedup_id": "c1",
      "url": "https://example.com/report?utm_source=news",
      "title": "",
      "publisher": "",
      "source_agent": "sub-1",
      "source_section": "claim",
      "source_index": 1
    }
  ],
  "citations_dedup": [
    {
      "id": "c1",
      "canonical_url": "https://example.com/report",
      "url": "https://example.com/report?utm_source=news",
      "title": "",
      "publisher": ""
    }
  ],
  "meta": {
    "num_agents": 2,
    "max_iter_per_agent": 50,
    "generated_at": "2026-04-07T00:00:00Z"
  }
}
```

Notes:

- `citations` stores raw citation occurrences with provenance back to the agent and section that emitted them.
- `citations_dedup` stores canonicalized URLs with tracking parameters removed.
- Worker and synthesis prompts expect exact source URLs in `citations` whenever a claim is backed by a tool result.
- If a worker returns non-JSON text, DeepFind keeps the text as `summary`, leaves `claims` empty, and records `gaps: ["non_json_output"]`.
