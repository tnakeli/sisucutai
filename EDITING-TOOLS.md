# SisuCutAI | Reusable analysis and editing decisions

Start with the [editing guide](EDITING.md) and [trip workflow](TRIP-EDITS.md). Run one local media job at a time. Use PowerShell from the repository root. Set $projectId and $assetId to an indexed project and recording. The examples below use source milliseconds on the original video clock. Range ends are exclusive.

```powershell
$cut = '.\.venv\Scripts\sisucutai.exe'
& $cut --json projects
& $cut --json catalog --project $projectId
& $cut --json status --project $projectId
& $cut --json feedback --project $projectId
& $cut --json recap --project $projectId --query 'blue jacket' --limit 8
& $cut --json transcript --project $projectId --query 'laughter'
```

Read the last plan and active decisions before starting a new revision. Search uses saved results without media decoding or model calls. The CLI remains the interface for the agent.

## Local speech and sound

Run this optional setup once on a new installation. It adds the audio dependencies to the project environment and downloads pinned [multilingual Whisper small](https://huggingface.co/Systran/faster-whisper-small) and [YAMNet ONNX](https://huggingface.co/mydubber-org/yamnet-onnx) files under the configured data root. The installer checks the two model binaries against SHA-256 digests. The analysis runs locally on CPU. Keep raw audio, transcripts and paths local.

```powershell
.\scripts\setup.ps1 -Audio
& $cut --json doctor
& $cut --json audio --project $projectId --asset $assetId --language fi
& $cut --json transcript --project $projectId --asset $assetId --limit 50
```

| Audio mode | Saved evidence |
|---|---|
| --mode levels | Peak level and abrupt increases in loudness. No optional models needed. |
| --mode events | Levels plus likely sounds such as voices or laughter. |
| --mode full | Default. Adds speech with word timestamps. Omit --language for automatic detection. |

Omit --asset only for the requested wider scope. Use --limit 3 to process up to three recordings with missing work. The catalogue checkpoints one-minute windows, with 1.5 seconds of speech context where available. A lighter pass preserves existing transcripts. Sound labels and transcripts are estimates. Check wind, overlapping voices, language changes and exact quotations by ear.

For a new film script, add "duck_db": 9 to lower the music by 9 dB during speech, with a 180 ms attack and a 450 ms release. Set "subtitles": true for a separate UTF-8 subtitles.srt. Both features default to off. Transcribe the chosen sound-bearing recordings before planning. The plan stores cues trimmed to the selected words and shifted to the edit clock. To create a sidecar from a matching saved revision, use the following command. An edited subtitle file is protected.

```powershell
& $cut --json film --project $projectId --edit $editId --revision $rev --script $scriptFile --stage subtitles
```

## Moments found on import

`index` and pilot `scan` measure new recordings locally. They read the motion sensor data from Insta360 X4 originals and the sound of every recording. No images leave the computer and no visual analysis starts. Two hours of X4 footage took about 30 seconds on the test computer.

```powershell
& $cut --json moments --project $projectId --kind jump --limit 10
& $cut --json moments --project $projectId --asset $assetId
& $cut --json moments --project $projectId --update
```

The last command fills in results for footage imported with an earlier version. It leaves visual observations alone.

| Kind | What it suggests | Saved measurements |
|---|---|---|
| `jump` | At least 0.18 s close to free fall | `air_s`, `landing_g`, rotation. `rise_m` assumes a landing at take-off height and `drop_m` a fall straight off an edge. |
| `impact` | Two seconds of hard shaking, such as a fall, a collision or a dropped camera | `shake_g`, `peak_g`, `tumble` for a large rotation |
| `g_force` | Sustained load, such as a compression, a banked corner or a deep turn. Vibration is averaged out. | `peak_g`, `peak_ms` |
| `surge` | Strong horizontal acceleration: a launch, braking or a fast corner | `peak_g`, `speed_change_kmh` |
| `action` | The most energetic riding. Large snow clouds often fall here. | `score` |
| `still` | At least four seconds with a steady camera | length |
| `shout` | A loud, high-pitched sound or a shout identified by the sound model | `evidence`, `pitch_hz`, `above_db`, `model_score` when available |
| `laughter` | Laughter according to the optional sound model from `setup.ps1 -Audio` | `model_score` |

- All results are estimates. Look and listen before choosing a cut. A swinging pole can resemble air time, and a radio voice can resemble a shout.
- A score of 1 is the detection threshold of that kind. Compare scores only within one kind. A list without `--kind` takes the best of each kind in turn.
- Shout searches rank matches with both pitch and sound model evidence first, then model-only and pitch-only matches. Scores order results within each group. If the optional model fails to load, import reports `sound_model` in `failed` and continues with pitch alone. Run `moments --update` after repairing the model.
- The sensor has no direction of travel. It cannot tell braking from acceleration or a corner, and it cannot measure speed, snow depth or snow quality. Turn rhythm and walking could not be recognised reliably in tests with real ski footage.
- Times use the original video clock. Sensor and sound events agreed within about two video frames in the X4 test recordings.
- `recap --query jump` also returns matching sensor and sound moments in a separate `moments` list.
- A new general analysis takes up to two extra samples per 36 seconds at jumps, impacts and voices. Shouts supported by both detectors come first. Pitch alone has the lowest priority. Cues less than 450 ms apart share one sample. Recordings analysed earlier keep their samples and need no new model calls.

Results belong to the content of the recording, so other projects and edits reuse them. The `detections` table stores the origin of every run: recording hash, detector and version, measured signal, sound model, thresholds, analysed range and time. The `moments` table refers to it. A changed detector adds a new run and keeps the earlier one as history. See [the catalogue tables](USAGE.md#catalogue-tables).

**To support another camera,** add a reader to `READERS` in `src/sisucutai/motion.py`. A reader returns acceleration in g, rotation in rad/s and times in milliseconds from the first video frame. The detectors need no changes. Test the reader with real files, including the clock offset. Only X4 files have been verified so far.

## Adaptive visual scouting

Use the general pass for new projects. Run audio first if speech and reactions should guide the sampling. To extend an older project, begin with a single recording or a known gap. Only broaden the analysis within the editor's requested scope.

```powershell
& $cut --json analyze --library --recap --project $projectId --sampling general --asset $assetId
& $cut --json analyze --library --recap --project $projectId --asset $assetId --start-ms 2000 --end-ms 5500
& $cut --json recap --project $projectId --query 'bike repair'
```

- The local pass measures motion, contrast loss and sound every 200 ms. General sampling spreads observations roughly four seconds apart, adds local peaks and uses cached audio cues. A second pass checks neighbours at 250 ms increments around high-value, uncertain or partially hidden events within a budget. A targeted window takes samples every 250 ms for up to 30 seconds. All selections snap to actual frames inside the recording or window.
- The visual model is Luna in Codex or Haiku in Claude Code. The text below names Luna and Astra. [Haiku through Claude Code](#haiku-through-claude-code) lists the differences.
- Luna receives up to 12 ordered reduced views of one recording per request. It returns activity, surroundings, mount, subject, evidence, tags, visibility, confidence and a target box where supported. The lower view on spherical sheets helps identify placement. A scene without a distinct subject can have an empty box.
- New adaptive projects default to general sampling. Projects with an earlier ski pass keep legacy sampling. A scoped --asset run preserves the project default. An explicit unscoped --sampling general or --sampling legacy selects the default for subsequent adaptive runs. Repeating the same general request reuses matching sample times from other general passes. Changes to the media, proxy, range, prompt, schema or model can require new work.
- Use --limit for the number of recordings needing fresh calls. Pause general sampling with the pause command, then repeat the same analysis to resume. Completed batches remain in SQLite. Avoid starting the separate dense library queue to resume a recap.
- The general pass writes conversation.html and conversation.json in the project directory. The earlier adaptive.html and recap.html remain separate. A targeted window alone never marks an entire recording complete.

## Recording conversations

The general pass keeps one continuing Luna thread per recording and analysis signature. A matched X4 original and proxy share one logical recording. Each visual turn carries up to 12 ordered reduced images and their source times. Detail and targeted turns can revisit earlier parts of the recording. Only missing timestamps receive new base observations. The model updates a running recording summary alongside each batch. Long conversations can be compacted by Codex. Individual accepted observations remain available in SQLite.

The coordinator prepares media serially. It starts up to four local `codex app-server` workers on demand over stdio. Each worker keeps its process open for the job. A recording keeps the same worker until completion, with at most one outstanding turn. The next recording receives its own thread, even when reusing the process. Workers exit when the job ends. A failed connection may require another process start. Unlimited runs start longer recordings first. Limited runs retain catalogue order. Both use the same source numbers in reports.

### Recording context from Astra

Before the first missing base samples of a full general analysis, GPT-6.3 Astra High receives up to five reduced images in one temporary thread on the same worker. The program divides the indexed source interval into five equal parts and uses the actual presentation time nearest each midpoint (10%, 30%, 50%, 70% and 90%). Very short clips use one part per second rounded up. Repeated presentation times collapse to one. Spherical samples use labelled horizon panels and a downward overview. Ordinary video uses upright images.

Astra estimates mount, main activity and setting independently at each instant. The coordinator compares labels at 70% confidence or higher, skips unknowns and records possible changes indicated by Astra or inferred from conflicting estimates. This threshold is a working heuristic. For each Luna slot, only matching confident labels from the surrounding samples are supplied. Outside the sampled span, the closest endpoint supplies context. A possible change suppresses the affected hint between its bounding samples. Other fields can still be useful. For example, a switch from skiing to dining can leave the camera mount unchanged. Sparse sampling can miss brief changes. Luna must prefer current visual evidence. Its prompt receives category labels, confidence values and change intervals. Free-text explanations stay in the local report.

The profile is saved before Luna starts. SQLite keys include recording and proxy hashes, source bounds, media kind, sample policy, prompt, schema and model. A pause after profiling can resume with no repeat Astra call. A targeted window may reuse a saved profile and never requests a full-recording profile. Completed recordings keep their observations without automatic backfill. Set `astra_context = false` under `[vision]` in the local settings to disable new profiles and their injection into upcoming turns. Previously saved observations and thread history remain in place.

### Haiku through Claude Code

When [the project uses Claude](USAGE.md#choose-the-image-service), Claude Haiku 5.5 does the work of both Astra and Luna. Sampling, the basic prompts, stored results and event checks stay the same, with these differences:

- Each turn runs `claude -p` once. It has no tools, plugins, MCP servers or project files and ignores API keys in the environment. The claude.ai sign-in and its usage limits apply.
- New samples use Low effort instead of Medium. Haiku reasons much more than Luna at the same level, and Low gave equally good labels and boxes in a comparison on real footage. Event checks and context samples use High.
- The prompt defines activities, camera placements and the value scale. Without the definitions Haiku gave lower values than Luna and confused a selfie pole with other mounts. Going uphill on skis should count as `hiking`, but Haiku still labelled a tested climb as `skiing`. Check the direction of travel in the frames.
- Text that is longer than the stored limit is cut after a full sentence. Claude Code would otherwise reject the whole answer and Haiku would write it again.
- Every image has a slot number beside it. Without one, Haiku mixed up neighbouring samples in long batches.
- Haiku gives positions in pixels of the attached image. The CLI converts them to the view and coordinates that Codex results use. If the position lies in another view than the one named, the position decides. A position outside the horizon views is stored as no target.
- The `astra_` fields in status and reports count recording context from either service. Each new turn stores its `model`, and `recap.images_by_model` shows how many samples each model saw.
- Claude Code keeps its conversations on this computer, including the reduced images, and deletes old ones after its `cleanupPeriodDays` setting. If a conversation is gone or contains a rejected answer, the next turn starts a new one with the saved recording summary. Observations stay in SQLite.

### Single visual pass and event review

| Luna effort | Scope | Effect on stored results |
|---|---|---|
| Medium | Every new coarse, detail or targeted sample | Store activity, evidence, mount, selected view, focal subject and box together. Keep separate event and framing confidence values and a running recording summary. |
| High | Possible falls, impacts, recoveries, burial, severe spray, visibility below 35% or confidence below 55% | Include up to two preceding and three following samples within 6.5 seconds of the trigger. Reassess the event, visibility and outcome in time order. |

If a High request boundary crosses a sharp change in visibility, check the transition again in one ordered group. The adjacent samples must be at most 1.5 seconds apart, with visibility reaching both 10% or less and at least 35% near that boundary. Include the approach and outcome where available. These additional High turns appear as `transition` reviews. Previously checked boundaries are reused.

The combined spherical request separates the four horizon rectangles with labelled headers. The top row is v1 then v2. The second row is v3 then v4. The square below is for placement context. A box is local to the selected rectangle and excludes the header. Ordinary video keeps its single upright view. Check the actual subject before using an automatic crop. A full-tile box gives little tracking information.

The gallery, search and tracking consume the combined observations. High updates event evidence while preserving combined Medium framing. Separate camera-only turns are reserved for unfinished older Low X4 samples. Earlier Low summaries, camera checks and completed conversations remain usable. Review counts include second looks at the same instants. A change to the review policy can invalidate its completion marker while preserving compatible base samples. The separate pilot, dense library and legacy modes retain their existing behaviour.

```powershell
& $cut --json analyze --library --recap --sampling general --project $projectId
& $cut --json status --project $projectId
& $cut --json pause --project $projectId
```

Use the first command to start or resume, the second to check progress and the third only when stopping. A pause drains in-flight requests. Each accepted turn commits its session binding and samples together. The next invocation resumes by exact thread UUID. Codex stores session history locally, including reduced images. Keep that history on the workstation for continuation. The SQLite backup protects observations and session identifiers. It does not contain the Codex session files.

Read `recap.general_ready` for completed conversations, `recap.conversation_images` for their total samples including work in progress, and `recap.last_run.active_recordings` for current workers. `independent_ready` counts prior independent batches by complete recording. `legacy_ready` counts completed ski passes. Combined `ready` includes older results. The HTML refreshes after each group of completed recordings and on normal exit or pause.

Independent batches cannot restore an earlier thread. The first conversational pass reuses local measurements, audio results and matching projections and submits fresh visual turns. Earlier batches retain their own cache keys. Unchanged conversational samples are reused on subsequent runs. The separate dense and legacy queues retain their existing behaviour.

Use `recap.visual_ready` for completed visual work and `recap.general_ready` for completion including any required visual transition checks. Compare `recap.combined_images` with `recap.conversation_images` to see how many base samples used the combined pass. `recap.reviewed_images` counts additional visual checks separately. The gallery and `videos[].astra_profile` in conversation.json show the estimates and possible changes.

For the last run, `calls` includes Astra. `calls_by_effort` and `images_by_effort` count Luna only. Read `astra_calls`, `astra_images`, `astra_changes` and `astra_usage` for new Astra work. The catalogue reports `recap.astra_profiles`, `recap.astra_images`, `recap.astra_changes` and `recap.astra_usage` across saved profiles. `recap.conversation_usage` counts accepted Luna conversation turns including reviews. Each recording contributes its latest cumulative counters once. `recap.usage` also includes the Astra profiles and earlier independent batches. Request times may overlap across recordings. Token counts alone do not measure subscription quota.

### Completion and historical corrections

General analysis ends after the last required visual turn. Each batch updates the running summary in the same recording conversation. Full runs, resumes and targeted windows skip the former automatic text-only review. A completed recording remains ready without a final review record. Repeating an unchanged run makes no model calls.

Earlier context reviews and corrections remain in SQLite. Their historical counts appear in `recap.revision_checks` and `recap.corrections`. Revised observations continue to feed search, tracking and reports. The gallery shows the supporting timestamp and reason, and the recording's `corrections` list in the JSON preserves the earlier and updated fields.

## Following a subject

Each example below is one six-field row for the film script's cuts array. Source numbers follow recap order. Start and duration are in seconds. Use words from the focal subject description. A mention of another person in the surrounding scene is insufficient to identify their position.

```json
[1, 2.0, 4.5, "track", {"target": "blue jacket"}, "Keep the lead rider in view through the turn."]
```

When the target is unambiguous in a reviewed frame, a manual seed can bypass visual inference.

```json
[2, 1.0, 3.0, "track", {"view": "flat", "offset_s": 0.3, "box": [250, 150, 500, 900]}, "Follow the person carrying the dish."]
```

The box gives left, top, right and bottom in thousandths of the selected view from its top left. The offset is relative to the trim. Use flat for an upright ordinary frame, v1 through v4 for individual spherical horizon panels, or down for the local 260° downward tracking projection. The entire contact sheet has a different coordinate system.

Local tracking measures the selected trim and reuses measurements between delivery shapes. Spherical planning compares a steady view, a lead into movement and a wider view. The close skier mode can use a snow-specific silhouette. Ordinary footage uses a moving crop or fits the whole frame if coverage is uncertain. Check the preview's review list, tracking method, longest gaps and estimated clipping. Inspect both formats through turns, obstructions and similar-looking subjects. Re-seed, shorten the trim, use manual camera keys or fit the flat frame if the target drifts.

## Cutting to music

```powershell
& $cut --json music --project $projectId --track music/score.wav
```

The local analysis returns the tempo, the first beat of each bar and the points where the music changes. Section levels are relative to the loudest section. A fast song can fit two tempos equally well. Check `half_beat_ambiguous` and `downbeat_margin`, then listen. Pass `--first-downbeat 0.56` or `--bpm 220` if the grid is off, and put the same values in the film script.

A cut length in the script can be seconds or music, such as `"2 bars"`, `"1 bar"` or `"3 beats"`. Cut points follow the beats of the current music cue and land on whole video frames. Use `"end"` as the time of the last manual camera key and as the length of a music cue, because the exact length in seconds follows from the music.

```json
"grid": {"first_downbeat": 0.56},
"cues": [[0, 0.56, "end", 0.05, 1.5]],
"cuts": [[1, 12.4, "2 bars", "keys", [[0, 170, -20, 115], [1.5, 190, -18, 115], ["end", 215, -18, 110]], "Follow the turn."]]
```

## Published films

```powershell
& $cut --json published --project $projectId --edit $editId --revision $rev --name 'Public title' --date 2026-01-31
& $cut --json published --project $projectId
```

Mark a revision once the editor says it is public. Later previews list the shots that reuse its source ranges and the share of new footage. Search results show `published_in`. This is information for the editor. Reuse stays allowed. Use `--remove` to undo a mark.

## Editorial memory

Record explicit decisions for the current project. Use either an exact shot in a saved revision, a source interval, or a tag. Examples are independent.

```powershell
& $cut --json feedback --project $projectId --edit $editId --revision $rev --shot s01 --action keep --note 'Keep the closing reaction'
& $cut --json feedback --project $projectId --edit $editId --revision $rev --at 0:32
& $cut --json feedback --project $projectId --edit $editId --revision $rev --at 0:32 --action reject --note 'Leave this out'
& $cut --json feedback --project $projectId --edit $editId --revision $rev --at 1:10-1:14 --action prefer
& $cut --json feedback --project $projectId --asset $assetId --start-ms 2000 --end-ms 4200 --action wider
& $cut --json feedback --project $projectId --tag cycling --action prefer
& $cut --json feedback --project $projectId --tag cycling --action clear
& $cut --json feedback --project $projectId --history
```

- Use `--at` for comments with a viewing time. One time selects the whole shot on screen. A range selects only the source parts inside it. Without `--action` the command only shows the shot. The edit can be any saved film in the project, so a comment such as "use the cloud at 1:12 in the other version" maps to its source.
- Prefer and avoid change future search and shortlist ranking. Tags accept these actions and clear. Reject removes matching peaks and blocks any overlap in a new plan.
- Keep boosts the source range. A keep recorded by shot also requires the entire range in later revisions of that edit.
- Wider expands automatic spherical film framing by 12% within limits. A tracked flat shot checks an extra margin. Reframe flags the shot for review. Manual keys and locked shots stay intact.
- Selection and camera decisions coexist. The latest in each group applies to that exact source interval. Clear removes both groups from the active set for that range. History remains in SQLite. Existing revisions retain their saved plan. Use a new selection or revision to apply changes.

## Music and review

Set credit to the actual on-screen music line, credit_detail to an optional second line, and license to the full metadata comment. Verify the required wording for the selected track. A missing second line stays blank.

Each QA pass recomputes technical measurements. A matching video hash preserves visual review, approval, delivery, notes and listening information. If the bytes change or an old report lacks a verifiable hash, the old report is saved under qa-history and the new review starts pending. Inspect the decoded file and listen before marking those tasks complete.

## Searching snow footage and moving camera views

A turn on firm snow, a steady climb or a panorama can be a highlight even when the skis throw up no snow. Use short English searches such as `wind ripples`, `skinning`, `edge turn` or `ridge reveal`. A camera may show surface texture, tracks and flying snow. Those clues alone cannot establish hardness, depth or snow stability. The search applies its spray and depth bonus only to explicit powder-related requests. Negated clauses such as “no fall is evident” are normally excluded from a positive search. Review candidates in context because wording can still be ambiguous.

For a new general pass, the framing prompt distinguishes a possible elevated pole from a view of uncertain origin. A skier may be visible only in the lower panel. Check that panel before selecting a static horizon. A full, unrestricted general run also checks cached X4 sheets for movement around stationary subjects on snow. To run just the local check on an existing adaptive project and refresh the gallery, use the following commands.

```powershell
& $cut --json recap --project $projectId --refresh-sweeps --query 'camera sweep'
& $cut --json recap --project $projectId --query 'orbit candidate'
```

The local check follows a compact dark foreground region in the downward projection. It looks for a sustained change in relative yaw or a large change in elevation angle across at least three samples. It saves candidate intervals in SQLite independently of the model labels. Search results include a `sweep_candidate` field. Its evidence rows give source milliseconds, world yaw and pitch in degrees. Inspect the actual movement before setting camera keys. A moving person, camera tilt or another object can produce similar geometry. A “height change” is a change in apparent angle. The detector cannot measure altitude, prove a drone was used or distinguish all mounts. A missing sheet, a similar background or a gap between samples can hide a move. This check uses existing images and makes no model calls.

## Film script options for exposed terrain

Use `"wind_filter": true` for a stronger high-pass filter on natural sound. Check that voices still sound clear. The setting preserves the original audio files. A shot with three or more manual `keys` moves in one continuous motion through the intermediate points. It holds still between equal keys and never swings past a key. Use `"linear_shots": ["s06"]` for a constant speed between keys, or `"stepped_shots": ["s06"]` to ease to a stop at each key. Choose the shortest intended path across the yaw boundary and inspect the whole move.

Set `"title_style": "ridge"` and supply three strings in `title` for a small heading, a main line and a subtitle. An optional three-line `end_card` replaces the on-screen music credit. Use it only when the music permits that choice. Keep the actual score information in `credit` and `license`. The title cards use Windows Segoe UI fonts. Without these options, the original title and credit behaviour remains available.


## X4 lens alignment

Ask the editor first, as soon as the import identifies new X4 recordings. Both `index` and pilot `scan` return one `x4_lens_question` with the affected `asset_ids`. The CLI returns JSON without waiting for input. The agent asks in the editor's language, skipping recordings already covered by an explicit answer.

> Did you use bare lenses, lens guards or ND filters on the Insta360 X4 for these recordings? You can also say if the setup varied or you are unsure.

Record the answer in the private project report against the listed IDs. For a mixed batch, ask which recordings used each setup. Leave uncertain recordings marked unknown. A previous shoot's setup and the camera's automatic selection do not confirm what was fitted. If the editor is unsure, use the comparison below before choosing a profile.

For new film scripts on the native video adapter, apply the confirmed `bare`, `guard` or `nd` profile to each matching asset in both formats. Keep unresolved cases on `auto` pending review. Leave earlier revisions intact.

If a horizon doubles or the snow bends in a narrow moving strip, check optics before making large camera moves. Compare the same frames, projection, field of view and direction on the original INSV with reframe360 recording-inspect and the --original option. Try --lens-profile auto, bare and guard. Compare several moving frames per recording, especially where a ridge, pole or backpack crosses the seam. The red overlay in a full-sphere inspection marks the seam. A visible seam crossing alone does not establish a defect.

In a film script, set `"lens_profiles": {"x4-asset-id": "bare"}` using actual asset IDs from the project. Omitted recordings keep `auto`. The native video adapter accepts `auto`, `bare`, `guard` and `nd` for X4 sources. The legacy software adapter only supports `auto`. Choose the profile for each recording from the physical setup and comparison frames. A profile applies to both the video preview and final projection, with independent cache entries. Existing analysis sheets and old masters remain unchanged. Review borderline frames in the decoded export. If nearby objects still split because of parallax, change the view, move the cut or use a different section of the recording.
