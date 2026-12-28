# SisuCutAI

**Find the few seconds you need in hours of footage.** SisuCutAI is a Windows command-line tool for searching large video collections, choosing camera angles and cutting films from ordinary video, native Insta360 X4 and [GoPro MAX 5.6K](GOPRO-MAX.md#native-gopro-max-56k) recordings and stitched **360° MP4** panoramas. Describe what you are looking for to an agent, then review the source timestamps and frames it finds.

> Find the rider in a blue jacket just before the trail splits. Show me the approach, the turn and the exit. Check the forward and rear views. Keep the original sound.

Once the footage is analysed, you can search for subjects, actions, places in a scene, spoken words or sounds. The local catalogue keeps the evidence for future cuts. A new brief or a portrait version can reuse the same observations.

## Why SisuCutAI?

**Sisu** is a Finnish word for the grit to keep going when things get tough. It takes a little sisu to sift through hours of footage for those few seconds when a skier nails a turn. **Cut** is the edit you make from moments like that. **AI** helps you find them.

On the command line, the name is `sisucutai`.

## An example from the field

[Watch Hokkaido 2026 Recap | Ski Touring & Freeride on YouTube](https://www.youtube.com/watch?v=tojwmudjbBs)

The project started with **78 Insta360 X4 recordings totalling 1 h 57 min 20 s**. Each camera original and its preview counted as one recording. The initial analysis measured motion, contrast and sound locally, then evaluated **1,235 sampled moments** using reduced views of the 360° scene. The finished 2 min 34 s edit uses 38 shots from 26 recordings.

A later analysis of the same library examined 4,037 sampled moments across all 78 recordings. It provided more detail for subsequent edits. These figures describe two runs on one collection. Sampling can miss brief events, especially during fast movement or occlusion.

The video is linked externally. The source recordings, sample frames and analysis stay with the editor.

## Architecture

[![SisuCutAI architecture. The agent calls the Windows CLI. Local media processing and optional visual analysis with Codex or Claude Code feed a searchable SQLite catalogue. The editor reuses it to plan, render and review films.](docs/architecture.svg)](docs/architecture.svg)

The CLI coordinates one local media job at a time. Up to four workers can analyse different recordings in parallel. Each recording keeps its own conversation. Accepted results are saved locally so a later search or edit can reuse them.

- **Search across recordings.** Look for a subject by visible details, an action or a change in the scene. The agent turns your request into searches over stored descriptions and tags, then checks the strongest matches. Treat clothing as a visual clue. The tool does not verify identities.
- **Find jumps, falls and shouts on import.** The tool reads the motion sensor of Insta360 X4 originals and the sound of every recording locally. It estimates air time, strong forces and sudden speed changes. [See what it detects](EDITING-TOOLS.md#moments-found-on-import).
- **Cut to the beat.** Give shot lengths in bars or beats of your own music.
- **Direct a 360° camera after recording.** Follow the route from a helmet camera, keep a rider in frame on a rear pole, track a subject or set manual camera keys. Check each crop in landscape and portrait.
- **Keep the sound.** Search locally transcribed speech, use natural audio, lower music during dialogue and export subtitle files. Supply your own music and credits.
- **Revise without losing earlier cuts.** Save feedback, camera paths and named revisions. The film workflow supports up to three minutes at 3840 × 2160 or 2160 × 3840. Review decoded frames and audio before delivery.

## Start on Windows

Install Git, [uv](https://docs.astral.sh/uv/), Python 3.11 or newer, and [FFmpeg and FFprobe](https://ffmpeg.org/download.html) with H.264 and AAC support. Put the FFmpeg tools on `PATH` for the offline checks.

**For a new installation, keep a private workspace beside the Git checkout.** This keeps project files, settings and exports out of Git and lets you back them up together. Keep camera originals in their own folders.

Run these commands in PowerShell from the parent folder. If you already have a catalogue, keep your current settings and read [how storage layouts work](USAGE.md#separate-code-and-private-projects) before moving anything.

```powershell
git clone https://github.com/rippe77/sisucutai.git
Set-Location sisucutai

New-Item -ItemType Directory -Path ..\sisucutai-data -ErrorAction Stop
$settings = @'
data_root = '.'
storage_layout = 'split'
profiles_dir = '../sisucutai/profiles'

[privacy]
allow_codex_images = false
allow_claude_images = false
'@
New-Item -ItemType File -Path ..\sisucutai-data\settings.local.toml -Value $settings -ErrorAction Stop
$pointer = "config_file = '../sisucutai-data/settings.local.toml'"
New-Item -ItemType File -Path .\settings.local.toml -Value $pointer -ErrorAction Stop

.\scripts\setup.ps1
$cut = '.\.venv\Scripts\sisucutai.exe'
& $cut --help
```

Setup creates the Python environment and runs `doctor`. Check that `data_root` points to `sisucutai-data` and `database_dir` to its `database` folder. Check `flat_available` and `x4_available` for your intended sources.

Edit `..\sisucutai-data\settings.local.toml` for tool paths and privacy settings. The ignored file in the checkout contains only the pointer. Omitted settings inherit [the defaults](settings.example.toml). Run the examples below from the checkout.

| Task | Additional requirements |
|---|---|
| Offline demo, indexing and local catalogue | No model account required. The demo uses FFmpeg test patterns. |
| X4 footage | A compatible Windows build of [reframe360](https://github.com/rippe77/reframe360) and matching INSV/LRV pairs. Set the executable paths in `settings.local.toml`. See the [adapter versions](TRIP-EDITS.md#optional-nvidia-rendering). |
| GoPro MAX 5.6K originals | Set `tools.reframe360_max` to the [MAX-capable build](GOPRO-MAX.md#native-gopro-max-56k). Check `gopro_max_available` in `doctor`. Keep the optional matching `.LRV` beside the `.360` for analysis and previews. The original supplies telemetry, audio and final video. |
| 360° MP4 footage | A stitched, monoscopic 2:1 equirectangular panorama and FFmpeg with the `v360` filter. Examples include full-sphere GoPro MAX and Insta360 Studio exports. |
| Adaptive visual analysis | Codex CLI with ChatGPT sign-in, or Claude Code with claude.ai sign-in, and [explicit opt-in](USAGE.md#cloud-analysis). Model availability and usage limits depend on your account. |
| Local transcription and sound events | Run `.\scripts\setup.ps1 -Audio` to download the optional dependencies and model files. |
| NVIDIA acceleration | A compatible GPU, drivers, FFmpeg and [video adapter configuration](TRIP-EDITS.md#optional-nvidia-rendering). Software encoding is the default. |

### Try a 25-second edit offline

```powershell
& .\.venv\Scripts\python.exe .\checks\acceptance.py --fixtures --out .\__pilot_demo__
```

Open `__pilot_demo__\review.html` locally. The four shots exercise timing, portrait framing and a silent section. Choose a new output directory to keep another run. This rehearsal needs no private footage, cloud calls or X4 camera.

### Search your own library

Choose a source folder outside the data directory. Indexing reads the files and checks recording pairs locally. Inspect unresolved items before analysis.

For new Insta360 X4 recordings, the agent asks once per import whether you used bare lenses, lens guards or ND filters. Tell it if the setup varied or you are unsure. When running the CLI directly, look for [`x4_lens_question`](EDITING-TOOLS.md#x4-lens-alignment) in the import result.

For **360° MP4** files, export the whole panorama so you can choose the viewing direction later. The importer reads spherical metadata automatically. For an eligible 2:1 MP4 without that metadata, the agent asks whether it is a 360° panorama or ordinary video. The project remembers your answer without changing the source. See [how to confirm a panorama](GOPRO-MAX.md#confirm-an-untagged-panorama). Stereoscopic 3D video with separate left and right eye views is unsupported.

```powershell
$sourceDir = Read-Host 'Folder containing your recordings'
& $cut --json index --project weekend --source $sourceDir
& $cut --json catalog --project weekend
```

For cloud analysis, read [what gets sent](USAGE.md#cloud-analysis) and sign in to Codex or Claude Code. Then set `allow_codex_images = true` or `allow_claude_images = true` under `[privacy]` in your local settings. Start with one recording. Remove `--limit 1` to continue through the remaining library when ready.

```powershell
& $cut --json doctor
& $cut --json analyze --library --recap --sampling general --project weekend --limit 1
& $cut --json status --project weekend
& $cut --json recap --project weekend --query 'blue jacket' --limit 5
```

Open `..\sisucutai-data\projects\weekend\analysis\conversation.html` for visual evidence. In the classic layout, open `.vs-data\projects\weekend\conversation.html`. The CLI matches all query words against saved English descriptions and tags. If a search is too narrow, try a single word such as `jacket`. Ask the agent to compare moments and build a [film script](examples/film.example.json) using your catalogue. For example, ask it to prepare a 45-second preview and wait for your review before rendering. Keep the same project ID when resuming.

## Working with Codex or Claude Code

Visual analysis runs through Codex with GPT-6 Luna or through Claude Code with Claude Haiku 5.5. The general pass uses a small set of frames for an initial camera and activity estimate, then keeps one conversation per recording. It checks difficult events at higher reasoning effort. See [the model and sampling details](EDITING-TOOLS.md#recording-conversations).

**Codex or Claude Code can direct the edit.** Claude Code has been used on Windows to search an existing catalogue, choose shots, set camera moves, render landscape and portrait 4K films and revise them from an editor's comments. It worked from [AGENTS.md](AGENTS.md) and the same `sisucutai --json` commands, without changes to the application. It reused the saved observations, so directing needed no new image analysis.

Start Claude Code in the private workspace and add the checkout with `--add-dir ..\sisucutai`. Ask it to read `AGENTS.md` and the role files under `.agents/skills`, which it may not discover by itself.

The signed-in services decide who looks at new footage:

| Signed in | Work directed from Claude Code | Work directed from elsewhere |
|---|---|---|
| Claude Code only | Haiku | Haiku |
| Codex only | Luna | Luna |
| Both | The agent asks you once per project and saves the answer | Luna, unless you choose Haiku |

See [how to choose or change the service](USAGE.md#choose-the-image-service). Finished analysis stays in use after a change. The two models describe the same frames differently, so expect small differences in labels and scores. In a first comparison on a few 360° ski recordings, Haiku located the rider more reliably but labelled a climb on skis as a descent, which Luna recognised. Try one of your own recordings before a large library.

## Privacy and storage

Cloud image analysis is off by default. When enabled, the application sends reduced images and analysis context to the service you allowed. Images may still reveal people, text and locations. Keep original media, proxies, audio, local settings, reports and catalogue backups private. An agent you run separately has its own access to the files and commands you give it.

Back up the private workspace and camera originals. Running setup without a settings file still creates the classic configuration with `.vs-data` inside the checkout. Codex and Claude Code store their conversation history separately, including the reduced images. See [catalogue backup and recovery](USAGE.md#reuse-an-analysis).

## Guides

| Goal | Read |
|---|---|
| Give an agent a task | [Project instructions and roles](AGENTS.md) |
| Try a small pilot with up to three recordings and 600 seconds | [Pilot guide](USAGE.md) |
| Search, sample and track a subject | [Analysis and editing tools](EDITING-TOOLS.md) |
| Use the separate dense analysis workflow | [Library guide](LIBRARY.md) |
| Import 360° MP4 footage and confirm missing projection metadata | [360° MP4 guide](GOPRO-MAX.md) |
| Choose shots, angles and timing | [Editing and framing](EDITING.md) |
| Prepare a script and render 4K versions | [Film workflow](TRIP-EDITS.md) |

## Development

From a configured checkout with FFmpeg and FFprobe on `PATH`, run the offline checks before changing code.

```powershell
& .\.venv\Scripts\python.exe .\checks\acceptance.py
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe .\checks\acceptance.py --cli .\.venv\Scripts\sisucutai.exe
```

The CLI test uses generated clips and a mock model. Hardware decoding, native X4 projections and hosted models require separate checks.

## Licence

SisuCutAI is released under the [MIT License](LICENSE). External tools, models and the linked film have their own terms.
