# GoPro MAX originals and 360° MP4 panoramas

## Native GoPro MAX 5.6K

The experimental native adapter reads a camera-original `.360` file with two 4096 × 1344 HEVC strips and GPMF metadata. It calls a [MAX-enabled reframe360 build](https://github.com/tnakeli/reframe360/tree/main). See the [renderer requirements](https://github.com/tnakeli/reframe360/blob/main/docs/GOPRO-MAX.md) for supported clocks, colour, sensor data and restrictions. The original works on its own.

Set this key under the existing `[tools]` section of your private TOML file. Paths are relative to that file. Keep the existing X4 and FFmpeg settings.

```toml
reframe360_max = '../reframe360/dist/max-win64/reframe360.exe'
```

Run `sisucutai --json doctor` and check `gopro_max_available`. The MAX fork and the X4 adapter have different command interfaces. An upstream version number alone cannot confirm MAX support. Use the import commands below and check for one `gopro_max` asset per original. The importer validates a real frame, the recording identity and the paired duration. A missing renderer or unsupported layout appears in `unresolved`. The editor only needs to answer the MP4 projection and X4 lens questions for those other types of recordings.

### Optional MAX preview file

Keep the camera's `.LRV` or `.lrv` file beside the original, for example `GS010001.LRV` and `GS010001.360`. Run the usual `index` for a library or `scan` for a pilot after adding or replacing a companion. The pair counts as one recording. The original determines its asset ID. The companion fingerprint stays in the private catalogue.

With an LRV-capable renderer, SisuCutAI can use a verified companion for analysis views, tracking projections, preview sheets and draft clips. The renderer applies the MAX proxy's own geometry and checks pairing and timing before use. A missing, ambiguous, changed or incompatible companion falls back to the original. The importer always verifies an original frame. Timing, telemetry, raw motion and contrast measurements, audio, detailed sphere inspection and final film export use the `.360`.

Check `max_source_quality` in the film preview result or `preview.json` for each MAX shot. A value of `proxy` indicates LRV pixels and `original` indicates full-resolution input. Older cached previews can report `unknown`. Preview caches distinguish different companions while completed observations, shot scripts and original export keys remain tied to the recording. Compare fine detail and seams against the original before delivery.

Use the [film stages](TRIP-EDITS.md#direct-assemble-and-review) with manual keys or tracked angles. MAX yaw is relative to the levelled initial direction of the whole recording. The native renderer uses per-frame orientation and gravity to hold the view through body motion. The camera path uses stereographic projection. Leave the lens profile on auto. Preview and export share the same shot curves and paired frame clock. SisuCutAI mixes the original stereo audio separately.

For an existing test project, keep the previous revisions. Older camera-relative yaw keys include corrections for body movement. Review the subject again in the new world view and author a new script and revision. The catalogue retains the asset ID and raw scalar measurements. Projected evidence and renders have separate cache keys. The X4 jump and impact detector does not read MAX telemetry.

Run `python -m pytest -q tests/test_max_import.py tests/test_max_camera.py tests/test_max_scout.py tests/test_max_providers.py` for offline adapter checks. For real footage inspect the rendered join, the fastest pan, both sides of each cut, any gravity warnings and the final sound. The film folder includes per-shot verification in `render.json`. A 4K output frame does not increase the detail captured in a narrow field of view.

### Optional NVIDIA video for MAX

Native MAX clips default to software. To try the [NVIDIA development build](https://github.com/tnakeli/reframe360/tree/feature/max-nvidia-pipes), keep its portable folder separate from the X4 tools. Update these keys in the existing sections of your private settings. Leave `render.backend` unchanged to keep the current X4, flat video and final film settings.

```toml
[tools]
reframe360_max = '../reframe360/dist/max-nvidia-win64/reframe360.exe'

[render]
max_backend = 'nvidia'
```

Keep FFmpeg and FFprobe beside that executable. The renderer gives `FFMPEG` and `FFPROBE` environment overrides priority. Run `sisucutai --json doctor` and check for `max_backend` set to `nvidia` and `gopro_max_available` set to `true`. With NVIDIA selected, the check also encodes a single synthetic frame to verify driver compatibility. If startup fails, check `max_encoder_error`. Test NVDEC separately with a real MAX export.

MAX preview videos use NVENC with either a verified LRV or the original. Original clip exports require both NVDEC and NVENC. Check each MAX clip in `render.json` for `decoder` set to `nvdec` and `encoder` set to `h264_nvenc`. Stills and inspection stay on software. If the renderer cannot confirm the requested codecs, the job fails. Set `max_backend = 'software'` to switch back. Changing the backend separates video caches and preserves completed analyses.

## Choose a stitched recording

Use a stitched, upright, monoscopic **2:1 MP4** that covers the entire sphere in equirectangular projection. The catalogue calls it `equirect`. A 2:1 frame size alone cannot identify a sphere. A flat export has already discarded the other directions. In [Insta360 Studio](https://onlinemanual.insta360.com/studio/en-us/operation-guide/file-management/instructions-for-vr-panoramic-video-editing-and-export), choose **2:1 (360° Panorama)** on the Project page and export an SDR MP4. Apply stitching and any desired stabilisation before export.

The MP4 reader identifies the layout from stream metadata. A compatible export from another camera can follow the same path. It requires one non-cover video stream, zero rotation and zero spherical yaw, pitch and roll. An explicit `2D` stereo descriptor is valid. Stereo layouts, HDR and wide-gamut inputs require conversion before use. Native `.360` files need a stitched export for this reader.

## Check the import locally

Run these commands in PowerShell from a [configured checkout](README.md#start-on-windows). Use a new library ID and a separate folder containing only the recordings you intend to index. Keep the data directory outside that folder.

```powershell
$cut = '.\.venv\Scripts\sisucutai.exe'
$project = 'max-check'
$source = Read-Host 'Folder containing the recording'
& $cut --json projects
& $cut --json index --project $project --source $source
& $cut --json catalog --project $project
```

Check the exit code and JSON `ok` after each command. For a folder with one supported recording, expect `data.asset_count` of 1 and an empty `data.unresolved` from `index`. Check `data.videos[0].kind` and `range_ms` in `catalog`. A pending analysis is normal. These commands do not call a vision model.

If a panorama is unresolved, check the container, aspect ratio, rotation, colour and stereo flags. Leave `kind` out of pilot range overrides so the scanner can classify the source. Never force lens data into a flat clip. FFmpeg needs the `v360` filter for stitched preview sheets.

## Confirm an untagged panorama

The importer recognises supported spherical metadata automatically. A single upright 2:1 MP4 video stream without projection or stereo tags can also be ordinary footage. Before analysis, check `data.mp4_projection_question` in the result of library `index`, pilot `scan` or `catalog`. It lists the affected asset IDs, dimensions and durations. The agent asks which recordings contain a stitched full sphere. Until answered, the catalogue shows them as `flat` and keeps the question available.

When using the CLI directly, repeat the import command with the current asset ID and one of these choices. Repeat `--projection` for several recordings in the same command.

| Choice | Effect |
|---|---|
| `equirect` | Confirm a full 360° panorama and enable spherical views and virtual camera keys. |
| `flat` | Confirm ordinary video and stop asking about this recording. |
| `auto` | Clear the saved answer and ask again if the projection is still unknown. |

For example, after checking the first listed recording in a library and confirming it is a full panorama, run the following commands.

```powershell
$catalog = & $cut --json catalog --project $project | ConvertFrom-Json
$id = $catalog.data.mp4_projection_question.asset_ids[0]
& $cut --json index --project $project --projection "$id=equirect"
& $cut --json catalog --project $project
```

For a pilot, use `scan` in place of `index`. Read the updated asset IDs from `catalog` after a change. Switching projection changes the ID prefix and which observations and renders can be reused. The project remembers decisions by file content across renames and reindexing. A replacement recording gets its own decision. No source file or shared stream metadata is modified.

Use the override only for a complete panorama. It cannot stitch raw lenses, restore a cropped view, process stereoscopic 3D or override conflicting spherical metadata.

For new visual observations, follow the [cloud consent instructions](USAGE.md#cloud-analysis) and the [adaptive workflow](TRIP-EDITS.md#scout). For an existing library, check its analysis mode before resuming. Use a fresh edit revision for new camera keys. See the [film workflow](TRIP-EDITS.md) for preview, render and QA.

## What changes in shared code

The spherical reader supplies views to the existing analysis and editing pipeline. It uses FFmpeg and OpenCV. The native X4 executable, settings schema, command names and cloud consent rules stay unchanged.

| Area and source files | Behaviour to review | Effect on existing sources |
|---|---|---|
| [Discovery](src/sisucutai/inventory.py) | Classify supported MP4s by stream metadata. When the reported video duration and frame count disagree by more than one nominal frame, check the final presentation timestamps. | Untagged MP4s retain ordinary handling. X4 still requires its verified INSV/LRV pair. |
| [Camera](src/sisucutai/camera.py) and [projection](src/sisucutai/equirect.py) | Inspect four directions, preview a chosen view and render animated stereographic camera keys. Interpolate yaw by the short route across ±180°. | X4 continues through `reframe360`. Ordinary footage keeps its upright fit or crop. |
| [Sampling](src/sisucutai/scout.py), [Luna](src/sisucutai/luna.py), [recap](src/sisucutai/recap.py), [adaptive](src/sisucutai/adaptive.py), [context](src/sisucutai/recording_context.py) and [tiered review](src/sisucutai/tiered.py) | Reuse the spherical panel layout. The four horizon views face 0°, 90°, 180° and −90°. Adaptive sheets add a downward view for context. | Flat frames stay single-view. The dense and pilot Codex cache keys for X4 and flat sources keep the original layout dictionary. |
| [Viewpoints](src/sisucutai/viewpoint.py), [motion](src/sisucutai/tracking.py) and [subject following](src/sisucutai/follow.py) | Convert a selected tile position back to a spherical direction with the matching camera optics. Use original media when no proxy is required. | X4 retains its lens curve and verified proxy. Flat tracking still moves a crop within the source bounds. |
| [Planning](src/sisucutai/plan.py), [evidence](src/sisucutai/evidence.py) and [pilot assembly](src/sisucutai/assembly.py) | Spherical shots can compete for the same story beats. Inspection uses absolute source times. Reframed previews use offsets within a shot. | A previously unresolved panorama can now change the shortlist on a new selection. Saved selections and revisions stay on disk. |
| [Film](src/sisucutai/film.py) and [finishing](src/sisucutai/finish.py) | Use the original first audio track. If a stitched export ends early, check its audio packet timestamps before padding and report substantial padding as `padded_tail_ms` in `sound.json`. | Flat shots in a final film containing a stitched panorama use the same limited-range Rec. 709 matrix as the spherical clips. This prevents a filter restart at a cut. Flat-only films keep their previous encoding path. |

### Camera and cache boundaries

MP4 yaw follows the exported panorama. A fixed yaw follows any rotation already present in the export. Check moving shots, the horizon and the longitude seam in every delivery shape. The projection stage decodes in software even when NVIDIA encoding is enabled.

Previews and renders select frames by their presentation timestamps, rounded to the catalogue's millisecond clock. A shot includes its start and excludes its end. Previewing the final millisecond shows the last frame inside the cut.

Indexing can now include recordings that were previously unresolved. A corrected duration or a newly admitted asset can change the manifest digest. Check `catalog` and the numbered `recap` list before reusing a script. Preserve the previous script and plan when preparing a new revision. Use `catalog --project ID --backup` to take a catalogue snapshot before a large reindex.

The scanner can reuse older non-spherical stream metadata. It reprobes older spherical entries. Clip keys distinguish the revised projection and colour conversion. A new clip encode does not itself require new model calls. Changes to source content, time range or analysis settings can require new observations.

## Verify a change

Run the [offline checks](README.md#development) first. Then run the focused tests from the repository root.

```powershell
& .\.venv\Scripts\python.exe -m pytest -q -rs tests/test_equirect.py tests/test_library.py
```

| Check | Expected result |
|---|---|
| Cache compatibility | Adding the MP4 reader preserves the pre-existing X4 and flat inference keys. |
| Pilot and framing | Both sphere inspection and the selected camera view are available. Roll agrees between stills and video. The first and last preview frames match the rendered cut at 23.976, 29.97 and 30 fps. |
| Mixed timeline | The synthetic flat / spherical / flat film decodes to 186 frames at 30 fps over 6.2 seconds. The colour test checks both Rec. 709 tags and decoded pixels. |
| Audio | Verified missing audio beyond the 120 ms tolerance is reported. A missing decode with later audio packets fails the render. |

**Real footage checked.** Two stitched GoPro exports exercised the end of the video and audio tracks. One export had valid frames after its declared video duration. The other had no audio packets past roughly 15 seconds despite a longer declared track. These are sample-specific findings.

**Untagged footage checked.** A separate offline test used 30-frame excerpts from the GoPro MAX and Insta360 X3 light-intensity recordings in the [University of Oslo AMBIENT dataset](https://doi.org/10.5281/zenodo.21611765). After confirmation, both untagged excerpts produced the same preview sheets and decoded 26-frame cuts as copies with spherical metadata. This check covered the processed clips in the dataset. Direct exports from other software can carry different metadata.

**Separate checks.** Synthetic tests cannot verify a physical X4 pair, NVIDIA hardware, every camera firmware or a hosted model. Check those paths independently before claiming coverage.
