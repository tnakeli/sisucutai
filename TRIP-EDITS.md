# SisuCutAI | Trip edits

Read [Editing and framing](EDITING.md) and any existing project report first. Use this workflow for an explicitly requested film. The pilot has separate commands. Run one media job at a time. Keep all generated files outside source folders.

## Resume a revision

Find the delivered edit IDs and revision numbers in the project report. Under `<data_root>/projects/<project>/edits/<edit>/vNNN/`, read `plan.json`, `preview.json`, `render.json` if present, `qa.json` and the available sheets. The plan includes the script. Check its manifest before using source numbers. A new cut or changed camera path needs a fresh script and revision. Reuse an existing revision only for matching work, such as resuming an interrupted render.

The PowerShell examples use `$projectId` for the chosen project, `$sourceDir` for a designated input folder, `$editId` for one cut, `$rev` for its positive integer revision and `$scriptFile` for its JSON script. Use the values recorded for the project.

Start with a private copy of the [fictional film script](examples/film.example.json). It assumes a flat recording followed by an X4 recording, with a score at least 16 seconds long. Run `recap --project ID` without a query and copy `data.manifest` into the script. Check `data.videos` for recording numbers and match the trims and camera methods to your own sources. Supply your own score and credits. Keep project scripts inside the local data directory.

## Scout

For general sampling, continue [one Luna conversation per recording](EDITING-TOOLS.md#recording-conversations) across the overview, detail requests and later targeted checks. Use `conversation.html` for the latest evidence. Keep earlier reports as historical references.

For an existing project, check its analysis type, active feedback and saved work first. The general adaptive pass covers arbitrary activities and camera placements. Older ski projects retain their original sampling strategy. See [the editing tools](EDITING-TOOLS.md) for precise windows, speech search, tracking and corrections. A search or a framing change alone does not require new analysis.

```powershell
$cut = '.\.venv\Scripts\sisucutai.exe'
& $cut --json projects
& $cut --json catalog --project $projectId
& $cut --json status --project $projectId
& $cut --json feedback --project $projectId
# For a project with an existing adaptive pass
& $cut --json recap --project $projectId
& $cut --json recap --project $projectId --query skinning --limit 8
```

Index a new source folder or check for changes within the requested scope. Check `mp4_projection_question` and [confirm untagged 360° MP4s](GOPRO-MAX.md#confirm-an-untagged-panorama) before analysis. Review unmatched pairs and mapping failures. X4 partners must have a matching directory, timestamp in the filename and sequence, a compatible layout and verified clock anchors. A creation tag discrepancy of up to one second is accepted only with audio and duration agreement within 40 ms. The same three-anchor verification still applies.

```powershell
# Only for requested discovery and adaptive analysis or resumption
& $cut --json index --project $projectId --source $sourceDir
& $cut --json analyze --library --recap --project $projectId
```

Both adaptive strategies measure motion, local contrast loss and audio levels at 5 Hz. General sampling adds detail around uncertain or important events and uses saved speech and sound cues. Legacy sampling uses blocks of up to 108 seconds. For spherical sources, the overhead view is projected into four horizon views locally. Check the [camera reference frame](GOPRO-MAX.md#camera-and-cache-boundaries) before planning a pan. Luna receives up to twelve reduced samples from one recording per request. Source paths, metadata and audio stay local. Repeating the adaptive command resumes missing work. The separate [dense library pass](LIBRARY.md) has its own cache and independent status. Check the `recap` field for adaptive progress.

The local HTML and JSON reports are in the project directory under the configured data root. A missing event can fall between samples. A helmet can resemble a short selfie pole. Check the physical evidence and movement in the preview. High spray can indicate a fall, and depth ratings do not measure snow depth. Preserve the before and after frames of the strongest hits.

## Direct, assemble and review

The JSON script binds a numbered source list to its manifest digest. Each cut gives the one-based source number in recap order, source start in seconds, duration in seconds or [bars and beats](EDITING-TOOLS.md#cutting-to-music), camera method, camera guide and editorial reason. The renderer refuses repeated ranges within a cut and limits the total duration to three minutes. A shorter brief takes priority.

| Film method | Camera decision and guide |
|---|---|
| `route` | Track the travel direction. The default snow POV starts at a horizontal field of view of 171° and pitch −34° in landscape, 98° and −31° in portrait. Check both the next turn and exposed ski tips. Adjust these values for other activities. |
| `selfie` | Track the near skier against snow. Check full-body coverage and equipment. For other backgrounds, trailing poles or a different subject, inspect the evidence and use manual keys as needed. |
| `keys` | Use 2–64 rows of `[shot-relative seconds, yaw, pitch, horizontal FOV]`. Times increase from zero to the shot duration. Angles are in degrees. Use for deliberate holds, unusual rigs, people, details and corrections through occlusion. |
| `flat` | Use FFmpeg with upright fit and deliberate padding. |
| `track` | Follow the focal subject on spherical or ordinary footage. Supply a [target or manual box](EDITING-TOOLS.md#following-a-subject). Inspect the preview for gaps, identity changes and clipping. |

X4 and [native GoPro MAX](GOPRO-MAX.md#native-gopro-max-56k) yaw use the world reference. A stitched MP4 uses the orientation of its exported panorama.

For `route` and `selfie`, supply an empty guide or `[yaw, pitch, horizontal FOV]` with an optional fourth value for maximum yaw deviation from the guide. Tracking still needs usable measurements. Inspect each preview before accepting the camera path. Both formats can share physical measurements for the same source interval and tracking method.

Music cues contain timeline start, track start, duration, fade in and fade out in seconds. Use a music file inside the data root. Automation rows give time and gain in dB. Original camera audio is retained, high-pass filtered, levelled and faded at the cuts. Set `credit` and optional `credit_detail` for the screen and `license` for the file metadata. See [local speech and sound](EDITING-TOOLS.md#local-speech-and-sound) for subtitles and music automation during speech. The title uses local Windows fonts. Each version has independent timing, overlays and camera choices.

These optional settings replace most custom assembly code.

| Script field | Effect |
|---|---|
| `title_art`, `credit_art` | A transparent PNG in the output size, or a folder with frames `0000.png`, `0001.png` and so on at 30 fps, inside the data root. A folder plays once from the start time and carries its own fades. |
| `credit_time` | Start and end of the closing credit in seconds. |
| `end_fade` | Length of the closing fade in seconds. The default is 0.55. |
| `grade` | Contrast and saturation. The default is `[1.025, 1.075]`. |
| `max_bytes` | File size limit. Portrait films default to 2,000,000,000 bytes. |

Read `checks` in the preview result before rendering. It gives the length, screen time per camera placement, the longest run with one placement and any overlap with [published films](EDITING-TOOLS.md#published-films). Its warnings cover pans faster than 90° per second, tracking gaps of at least 0.8 seconds and music that runs past the end. Inspect these shots first. Use manual keys through a long tracking gap.

The mix is test-encoded and lowered if its decoded peak would exceed −1 dBFS. `sound.json` records the change. QA rejects audio that reaches full scale.

Run the stages for each requested format. Check exit status and JSON `ok` after each stage. A preview request stops after review of the preview.

```powershell
& $cut --json film --project $projectId --edit $editId --revision $rev --script $scriptFile --stage preview
# Inspect the preview sheets before rendering the selected revision.
& $cut --json film --project $projectId --edit $editId --revision $rev --script $scriptFile --stage render
& $cut --json film --project $projectId --edit $editId --revision $rev --script $scriptFile --stage qa
```

New film plans use 3840 × 2160 for 16:9 or 2160 × 3840 for 9:16. Legacy plans without a size retain their original 1080p dimensions. Render from originals at 30 fps with H.264 and 48 kHz stereo AAC. Keep previews and tracking proxies small. Check decoded sheets, timing, audio peaks and skipped or repeated frames. For paired cuts compare the actual source ranges and timeline, then inspect each framing. Save versioned copies and [update the project report](EDITING.md#leave-a-handoff). The human editor retains final approval.

## Portrait delivery

The suggested delivery target for a finished 9:16 file is **2160 × 3840 and strictly under 2,000,000,000 bytes**, including audio and MP4 overhead. Landscape delivery has no corresponding size cap.

The `render` stage caps the bitrate for portrait films, so its file normally fits. It stops before publishing the file if the limit is exceeded. Use the following steps for files made in another way.

1. If the full-quality file already fits, use it. Otherwise target about 1.90 GB to leave headroom. Estimate the average video budget in bit/s as `floor(8 * 1900000000 / duration_seconds) - audio_bits_per_second`.
2. Use variable bitrate and NVDEC/NVENC where available. Reuse the verified 4K shots, framing, overlays and audio mix. Preserve the full duration and earlier masters. Save the smaller version under a separate name.
3. Check `(Get-Item -LiteralPath $portraitFile).Length` on the completed MP4. If the result is 2,000,000,000 bytes or more, lower the video bitrate and repeat. Verify playback, dimensions, frame count and audio sync. Record the measured size and link the compliant file as the primary portrait delivery.

## Optional NVIDIA rendering

The example settings use software encoding. [Native GoPro MAX clips](GOPRO-MAX.md#optional-nvidia-video-for-max) have their own `render.max_backend` switch. For X4, ordinary video and final film assembly on compatible NVIDIA hardware and FFmpeg builds, edit the existing section in your local settings.

```toml
[render]
backend = 'nvidia'
reframe360_video = '..\reframe360\dist\speed\reframe360.exe'
```

Keep the FFmpeg and FFprobe supplied with the video build beside it. The video adapter uses reframe360 0.6.4 and writes a temporary shot specification with world stabilisation, stereographic projection, separate camera curves and linear playback at the exact source rate. Proxy video previews use NVENC. The preview command has no decoder option. Full X4 renders require NVDEC, NVENC and a successful native verification for every shot. Still sheets use the existing 0.5.0 adapter to preserve their layout. Existing observations and tracking measurements remain reusable.

For the final film, the FFmpeg under `[tools]` uses CUDA hardware decoding, CPU filters for the overlays and colour adjustments and H.264 NVENC with preset P6, high quality tuning and target quality 16. The same backend also applies to ordinary video segments and pilot drafts. The CLI reports configured tools and codecs in `doctor`. The real render checks the native response and records per-shot results in the revision's `render.json`. Inspect the encoded file separately with `--stage qa`.

Render cache keys distinguish the accelerated pipeline from previous software renders. Repeating an interrupted render reuses completed matching shots. Existing finished revisions stay immutable. Select a new revision to re-render a finished edit with another backend.
