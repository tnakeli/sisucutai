# SisuCutAI | Run the pilot

## 1. Prepare the local installation

For a new installation, follow [Start on Windows](README.md#start-on-windows) to create a private workspace beside the checkout. Run the pilot commands from the checkout. Repeating `.\scripts\setup.ps1` preserves the local settings and catalogue.

The CLI checks `--config PATH`, then `SISUCUTAI_CONFIG`, then the installation's `settings.local.toml`. Relative settings are based on the TOML location. Explicit command arguments are relative to the working directory. Tool lookup tries configured executables, neighbouring tools and PATH. The default installation expects the Windows build at `..\reframe360\dist`.

### Cloud analysis

The default configuration blocks image uploads. To analyse authorised footage, sign in to a service and allow it under `[privacy]` in the settings file shown by `doctor` under `config`. Codex needs `codex login` and `allow_codex_images = true`. Claude Code needs a claude.ai sign-in and `allow_claude_images = true`. A permission covers one service only. Keep the setting off for the offline rehearsal. Keep each project's permissions separate with `--config` if needed.

In Codex, the pilot uses GPT-6 Luna Low. The [general adaptive pass](EDITING-TOOLS.md#recording-conversations) uses GPT-6.3 Astra High for sparse context, Luna Medium for observations and framing, and Luna High for selected event checks. In Claude Code, Claude Haiku 5.5 does all of this work, with Low effort for observations and framing and High for the rest. The CLI supplies reduced images, relative timing, analysis instructions and context. People, signs and other identifiable details can still be visible. Keep full videos, proxies, audio and paths local. Codex and Claude Code store session history separately from the catalogue. Claude Code also adds its own context to a request, such as the account's email address and the name of an empty working folder.

The `doctor` command checks both logins without making a model request. See `vision_services` in its result. The first uncached batch confirms actual model access. The subscription's usage limits apply. Start with one worker. Up to four can run at once while local media operations remain serial. Changing the worker count preserves the observation cache.

#### Choose the image service

With `backend = 'auto'` under `[vision]`, the CLI uses the service that is signed in. If both are signed in and Claude Code directs the work, `index` and `scan` return `vision_question`. New image work stops with `VISION_CHOICE` before sending anything. The agent asks the editor and saves the answer for the project:

```powershell
& $cut --json vision --project weekend
& $cut --json vision --project weekend --use claude
& $cut --json vision --project weekend --use codex
& $cut --json vision --project weekend --use ask
```

The first command shows the current choice, sign-ins and permissions. The last one forgets the answer. Outside Claude Code, Codex is used when both are signed in and no answer is saved. Set `backend = 'codex'` or `'claude'` to fix one service for every project. A saved answer stays valid if you sign out of that service. Analysis then stops with `MODEL_OFFLINE` until you sign in or choose again.

A change affects new images only. Accepted observations, event checks and recording profiles from both services are read together. An interrupted dense pass reuses matching samples, complete camera batches and the recording summary. A change to the summary or camera hints can require new detail samples. Each service continues its own conversations. The pilot keeps separate observation sets for each service. Its `select --refine` command checks the service choice before requesting new images.

See [NVIDIA settings](TRIP-EDITS.md#optional-nvidia-rendering) to configure accelerated video processing.

### Reuse an analysis

Each successfully validated batch is checkpointed to `scout.sqlite` in the `database_dir` reported by `doctor`. A new edit ID or profile reuses the same source observations. Use `select` without `--refine` for a new shortlist with zero model calls. Choose a new edit ID to keep earlier selections separate. An explicit `--refine` can add samples. Resume an interrupted run with the same `analyze --pilot` command. There is no automatic cloud retry. A changed source, proxy, projection, prompt or model can require new observations. Prompts are versioned by content. Hosted model IDs identify the requested service model.

`catalog` shows counts per video for the current model and lists edits for the backend. It works while the media is offline. The optional `--backup` creates an integrity-checked snapshot of the entire catalogue in `backups/` under the data root, including all projects and private local paths. Protect these files. Back up the project folders and media separately for full recovery. Restore to a separate data directory with all SisuCutAI processes stopped. Set `data_root` in a copy of your settings file to the restored directory, keep the same `storage_layout` and run `doctor` with that configuration. Copy the snapshot to `database_dir` as `scout.sqlite`. The original source paths must be available to edit or render.

## 2. Try the offline rehearsal

Use PowerShell from the project directory with Python 3.11+, FFmpeg and FFprobe available. The retained demo directory must be new. If FFmpeg and FFprobe are already on PATH, skip the first line.

```powershell
$env:PATH = (Resolve-Path '..\reframe360\dist').Path + ';' + $env:PATH
& .\.venv\Scripts\python.exe .\checks\acceptance.py
& .\.venv\Scripts\python.exe .\checks\acceptance.py --fixtures --out .\__pilot_demo__
```

Open `__pilot_demo__\review.html` locally. Its player uses `draft.mp4` and its clickable frames come from `output-sheet.jpg` next to it. These are synthetic test patterns. Expect four shots, a change to a framed portrait image at 13 seconds, silence from 13 to 20 seconds and a return to the opening camera with sound at 20 seconds. Run without `--out` to use disposable files. This is a timing and assembly test. It does not evaluate ski footage, stitching or model quality.

## 3. Run a real pilot after installation

Run the following sections separately and stop on error. Replace the sample path before starting. The helper passes an argument list directly to the executable and checks the JSON response.

```powershell
$cut = (Resolve-Path '.\.venv\Scripts\sisucutai.exe').Path
function Invoke-SisuCutAIPilot {
    param([string[]]$Arguments)
    $response = & $cut --json @Arguments
    $code = $LASTEXITCODE
    $result = $response | ConvertFrom-Json
    if ($code -ne 0 -or $result.ok -ne $true) {
        throw "SisuCutAI failed ($code) $($result.error.message) $($result.error.hint)"
    }
    $result.data
}
$project = @('--project','ski-demo')
$edit = $project + @('--edit','luna-pilot')
$sample = '.\samples\pilot'
$brief = '.\briefs\powder-pilot-25.json'
Invoke-SisuCutAIPilot -Arguments @('doctor')
Invoke-SisuCutAIPilot -Arguments (@('init') + $project + @('--source',$sample))
Invoke-SisuCutAIPilot -Arguments (@('scan') + $project)
```

Check the IDs, kinds, coverage and unresolved X4 pairs before spending model time. A fresh analysis requires a [signed-in image service](#choose-the-image-service). The `mock` backend is only for synthetic tests. It assigns fictional labels to exercise the edit. Store a mock configuration separately from real settings.

If `scan` returns `mp4_projection_question`, ask which untagged 2:1 MP4s contain a full 360° panorama. Repeat `scan --project ID` with `--projection ASSET_ID=equirect` for each confirmed panorama and `--projection ASSET_ID=flat` for each confirmed ordinary video. [Projection choices](GOPRO-MAX.md#confirm-an-untagged-panorama) are saved separately from pilot ranges.

### Optional source ranges

Save a JSON object outside the sample folder, such as `ranges.json`. Use exact source-relative filenames with forward slashes and half-open millisecond intervals measured from the first presentation timestamp. Specify the original for a pair. This example also confirms a reviewed multi-track MOV as ordinary video. The first non-cover video stream is used. Leave `kind` unset for [supported spherical recordings](GOPRO-MAX.md). The flat override still rejects spherical metadata, and HDR requires conversion.

```json
{
  "X4/VID_20260101_120000_00_001.insv": {"range": [12000, 137000]},
  "Phone/take.mov": {"kind": "flat", "range": [0, 17000]}
}
```

```powershell
Invoke-SisuCutAIPilot -Arguments (@('scan') + $project + @('--options','.\ranges.json'))
```

The project remembers the scan options. Supply an empty object to restore automatic allocation. Every supported recording in the designated folder counts towards the limit. Unspecified ranges share the remaining time. Rename files only between runs and rescan before continuing. Rescan after changes to the folder or source files.

X4 discovery pairs a VID original with one LRV in the same folder by date, time and counter. Both `_01_` and `_11_` proxies are recognised. Keep both camera files present. The pilot requires a near-zero offset at three audio anchors, or three distinctive lens-motion matches if audio is unavailable. An ambiguous match blocks the asset. Treat separate cameras as independent takes.

### Observe and select

```powershell
Invoke-SisuCutAIPilot -Arguments (@('analyze') + $project + @('--pilot'))
Invoke-SisuCutAIPilot -Arguments (@('select') + $edit + @('--brief',$brief))
Invoke-SisuCutAIPilot -Arguments (@('candidates') + $edit + @('--limit','20'))
$review = Invoke-SisuCutAIPilot -Arguments (@('review') + $edit)
$review.report_path
```

Review the event sheets. Use ordinary clips wherever they add context, a stronger reaction or a better angle. Compare potential matches from different cameras before claiming continuity. Create a first plan, then check its previews before assembly.

```powershell
$plan = Invoke-SisuCutAIPilot -Arguments (@('plan') + $edit)
$plan.plan_path
$revision = @('--revision', [string]$plan.revision)
Invoke-SisuCutAIPilot -Arguments (@('preview') + $edit + $revision)
```

When the framing looks usable, make and check the draft.

```powershell
Invoke-SisuCutAIPilot -Arguments (@('draft') + $edit + $revision)
Invoke-SisuCutAIPilot -Arguments (@('qa') + $edit + $revision)
```

## 4. Correct a shot without repeating inference

> Keep the selected turn and natural sound. For the portrait shot, compare the full frame with a reviewed crop. For the X4 shot, check the skier before the spray, at the peak and on exit. Fix only the affected shots and save a new revision. Reuse existing observations and report the new call count.

To import a corrected plan, edit a copy of the JSON. Set `base_revision` to the current revision, increment `revision` by one and keep valid candidate IDs. Never overwrite the previous plan. Repeat preview, draft and QA with the returned revision. A shot marked `"locked": true` must stay unchanged in later revisions.

For a reviewed upright crop, use `"framing": {"mode":"crop","rotation_applied":true,"rect":[0.05,0.1,0.9,0.8],"reviewed":true}`. Rectangle coordinates specify left, top, width and height in fractions of the upright picture. Fit and crop preserve display aspect ratio and may add padding. FFmpeg applies metadata rotation once. The native X4 path uses world mode and a Rec.709 proxy draft. X4 keyframe offsets are shot-relative. Native keyframe times include source in-time exactly once.

```powershell
$file = Read-Host 'Path to revised plan JSON'
$plan = Invoke-SisuCutAIPilot -Arguments (@('plan') + $edit + @('--import',$file))
$revision = @('--revision', [string]$plan.revision)
Invoke-SisuCutAIPilot -Arguments (@('preview') + $edit + $revision)
```

After interruption, repeat `analyze --pilot` on the same project to resume unchanged coverage. For a cached rerank, run `select` without `--refine`. Check `vision_calls` is zero. Finish with `templates/pilot-report.md`. Review a new revision only if there was a concrete issue. Stop after at most three revisions.

Open the `report_path` returned by QA locally. Each revision has its own `review.html`, `selection.json`, `events.json`, camera sheets, `plan.json`, `preview.json`, `segments.json`, `draft.mp4`, `output-sheet.jpg` and `qa.json`. Technical checks cover the actual decoded frames, sound, padding and timing. Check framing, movement, action, sound and story by playing the draft. Approval remains a human decision.

The data root holds the catalogue and project folders. Preserve them across edits. The `cache/shots` folder contains reusable encoded segments and can be evicted between jobs. Existing reports, revisions and observations remain available. Do not edit the database or the saved plan in place.

### Catalogue tables

The catalogue is one SQLite file, `scout.sqlite`. Opening it with a new version adds missing tables and leaves the existing data as it is. `schema_versions` lists the additions.

| Table | Contents |
|---|---|
| `records` | Documents by category and ID, such as inventories, visual observations, speech, feedback, film plans, music grids and published edits |
| `detections` | One row per local detector run: recording SHA-256, detector, version, measured signal, sound model with its file hash, thresholds, analysed range and time |
| `moments` | One row per finding: the detection it came from, kind, start and end on the original clock, score and measurements |
| `library_items`, `runs`, `errors` | Queue state, job history and failures |

A moment always points to the run that produced it, and the run points to the recording by content instead of a path. A music grid stores its file hash, analyser version and settings. A published edit stores its revision, plan digest and source ranges.

## Separate code and private projects

The [recommended setup](README.md#start-on-windows) uses two sibling directories. To customise it,
place a single line such as `config_file = '../my-workspace/settings.local.toml'` in the
ignored `settings.local.toml` in the checkout. Copy the example settings to the target
file. All relative paths in that file use its own directory as the base. Change the existing `data_root` to `'.'`,
set `profiles_dir = '../sisucutai/profiles'` and add `storage_layout = 'split'` above the first table.
Check your tool paths and run `sisucutai doctor` before importing footage. An explicit
`--config` takes precedence over `SISUCUTAI_CONFIG`, followed by the checkout settings.

The default `classic` layout keeps existing installations compatible. In `split`, the catalogue
and worker lock live under `database/`. Project reports and frames go under
`projects/<id>/analysis/`, beside `edits/`. Use `projects/<id>/exports/` for deliveries and
`music/` for private score files. Reference scores relative to the data root. Original
footage can stay outside the workspace. A split workspace also accepts private input
copies under `sources/`, which is reserved for source media.

Changing the setting does not move an existing catalogue. Back up the database and projects
first. Keep stored paths and plan references consistent when moving any private files.
