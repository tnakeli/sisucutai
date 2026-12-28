"""Original-media assembly, local audio mixing, titles and decoded review."""
from fractions import Fraction
from pathlib import Path
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import film, tracking, inventory, music as score_timing
from .core import digest, load, publish, require, retain_review

RATE = 48000
CEILING = -1.  # Highest decoded AAC peak in dBFS.
PORTRAIT_BYTES = 2_000_000_000


def sound(cfg, a, start, n, wind_filter=False, *, report=None):
    if not a["audio"]:
        return np.zeros((n, 2), np.float32)
    at = start + a["start_s"]
    require(type(wind_filter) is bool, "Use true or false for wind_filter.")
    filters = ("highpass=f=190:p=2,highpass=f=140:p=2" if wind_filter else
               "highpass=f=105:p=2,highpass=f=67:p=2")
    raw = cfg.ff("-ss", max(0,at-a["format_start"]), "-copyts", "-i", a["path"],
                 "-map", "0:a:0", "-af", f"asetpts=PTS-({at})/TB,aresample=48000:first_pts=0,"
                 f"{filters}", "-ac", 2, "-t", n/RATE,
                 "-f", "f32le", "-")
    samples = np.frombuffer(raw, np.float32).reshape(-1, 2)
    if len(samples) < n - .12 * RATE:
        # Some stitched exports advertise a full-length audio track even
        # though the last AAC packet ends much earlier. Verify the actual
        # packet boundary before accepting silence at the end of the source.
        require(a["kind"] == "equirect", "Source audio ended too early.")
        packets = cfg.probe(a["path"], "-select_streams", "a:0",
                            "-show_entries", "packet=pts_time,duration_time").get("packets", [])
        end = max((float(p["pts_time"]) + float(p.get("duration_time", 0))
                   for p in packets if "pts_time" in p), default=None)
        require(end is not None and end <= at + len(samples) / RATE + .12,
                "Source audio ended too early.")
        if report is not None:
            report["padded_tail_ms"] = round((n - len(samples)) * 1000 / RATE)
    return np.pad(samples[:n], ((0,max(0,n-len(samples))),(0,0)))


def rms_db(samples):
    return float(10*np.log10(1e-10+(samples**2).mean()))


def peak_db(samples):
    return float(20*np.log10(1e-9+np.abs(samples).max()))


def write_wave(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setparams((2,2,RATE,len(pcm),"NONE","not compressed"))
        w.writeframes((pcm*32767).astype("<i2").tobytes())


def settle(cfg, path, pcm):
    """AAC can overshoot the mix. Measure a trial encode and lower the level only when needed."""
    trial, trim = path.with_name("mix-trial.m4a"), 0.
    try:
        for _ in range(4):
            write_wave(path, pcm*10**(trim/20))
            cfg.ff("-i", path, "-c:a", "aac", "-b:a", "256k", "-y", trial)
            peak = peak_db(np.frombuffer(cfg.ff("-i", trial, "-f", "f32le", "-"), np.float32))
            if peak <= CEILING:
                return round(trim, 2), round(peak, 2)
            trim -= peak-CEILING+.05
    finally:
        trial.unlink(missing_ok=True)
    require(False, "Could not bring the audio peak under the limit.", "Lower music_db and natural_db.")


def mix(cat, data, folder):
    script = data["script"]
    cfg = cat.cfg
    assets = cat.get("manifest", data["project"])["assets"]
    natural = []
    levels = []
    for shot in data["shots"]:
        n = (shot["source_out_ms"]-shot["source_in_ms"])*48
        a = assets[shot["asset_id"]]
        level = dict(shot=shot["shot_id"])
        samples = sound(cfg, a, shot["source_in_ms"]/1000, n, script.get("wind_filter", False), report=level)
        db = rms_db(samples)
        # Limit gain on quiet shots, preserve short impacts and ease through hard cuts.
        samples *= 10**(min(16,-23-db)/20)
        edge = min(n//3, round(.040*RATE))
        ramp = np.linspace(0,1,edge)[:,None]
        samples[:edge] *= ramp
        samples[-edge:] *= ramp[::-1]
        natural.append(samples)
        levels.append(dict(level, source_dbfs=round(db,2)))
    bed = np.concatenate(natural)
    score = cfg.root/script["music"]
    require(score.resolve().is_relative_to(cfg.root) and score.is_file(), "Local score unavailable.")
    track = np.frombuffer(cfg.ff("-i", score, "-ac", 2, "-ar", RATE, "-f", "f32le", "-"),
                          np.float32).reshape(-1,2)
    music = np.zeros_like(bed)
    for cue in script["cues"]:
        at, start, seconds, fade_in, fade_out = [round(t*RATE) for t in score_timing.cue_times(cue, len(bed)/RATE)]
        require(0 <= at and 0 <= start and fade_in+fade_out <= seconds and seconds > 0 and
                0 <= fade_in and 0 <= fade_out and start+seconds <= len(track) and
                at+seconds <= len(bed), "Music cue out of bounds.")
        piece = track[start:start+seconds].copy()
        if fade_in:
            piece[:fade_in] *= np.linspace(0,1,fade_in)[:,None]
        if fade_out:
            piece[-fade_out:] *= np.linspace(1,0,fade_out)[:,None]
        music[at:at+seconds] += piece
    for name, audio in (("music_db", music), ("natural_db", bed)):
        envelope = np.array(script[name], dtype=float)
        require(len(envelope) and np.all(np.diff(envelope[:,0])>0), "Unordered audio automation.")
        gain = np.interp(np.arange(len(audio)), envelope[:,0]*RATE, envelope[:,1])
        audio *= (10**(gain/20))[:,None]
    if script.get("duck_db"):
        from .audio import duck
        duck(music, data["speech"], script["duck_db"], RATE)
    pcm = .91*np.tanh((bed+music)*1.12)
    path = folder/"mix.wav"
    trim, peak = settle(cfg, path, pcm)
    publish(folder/"sound.json", dict(sources=levels, mix_dbfs=rms_db(pcm)+trim, score=script["credit"],
                                      peak_trim_db=trim, encoded_peak_dbfs=peak))
    return path


def lettering(size, path, title, credit=False, detail=""):
    """High contrast opening lockup and a small closing music credit."""
    w,h = size
    portrait = h>w
    scale = max(1, round(min(size)/1080))
    base = Image.new("RGBA", size, (0,0,0,0))
    draw = ImageDraw.Draw(base)
    def line(text, font, max_w, top, height, spacing=0, fill="white"):
        height *= scale
        spacing *= scale
        for px in range(height, 9, -1):
            face = ImageFont.truetype(str(Path("C:/Windows/Fonts")/font), px)
            width = sum(face.getlength(ch) for ch in text)+(len(text)-1)*spacing
            if width <= max_w:
                break
        x = (w-width)/2
        for ch in text:
            draw.text((round(x),top),ch,font=face,fill=fill,anchor="lt")
            x += face.getlength(ch)+spacing
    if credit:
        for i in range(h//3):
            y = h-1-i
            draw.line((0,y,w,y),fill=(6,15,28,round(195*(1-i/(h//3)))))
        y = int(h*(.783 if portrait else .87))
        line(title, "arialbd.ttf", w*.77, y, 29, 1)
        if detail:
            line(detail, "arial.ttf", w*.76, y+43*scale, 21, 1)
    else:
        draw.rectangle((0,0,w,h),fill=(4,13,28,93))
        top = round(h*(.415 if portrait else .39))
        r = (46 if portrait else 53)*scale
        cx,cy = w//2, top-round(r*1.98)
        draw.ellipse((cx-r,cy-r,cx+r,cy+r),fill=(244,49,53,255))
        line(title[0], "impact.ttf", w*(.81 if portrait else .7), top, 258, 3)
        line(title[1], "arialbd.ttf", w*.75, top+(180 if portrait else 241)*scale, 44, 13)
    base.save(path)


def ridge_card(size, path, lines, closing=False):
    """Keep place titles clear of the lower part of a follow shot."""
    w, h = size
    portrait = h > w
    require(isinstance(lines, list) and len(lines) == 3 and
            all(isinstance(s, str) and 0 < len(s) <= 64 for s in lines),
            "The ridge style needs three short lines per card.")
    scale = min(size) / 1080
    canvas = Image.new("RGBA", size, (0,0,0,0))
    draw = ImageDraw.Draw(canvas)
    span = int(h * (.50 if portrait else .65))
    for y in range(span):
        a = round(156 * (.5 + .5 * np.cos(np.pi*y/span)))
        pos = h-y-1 if closing else y
        draw.line((0,pos,w,pos), fill=(6,26,45,a))
    cx = w / 2
    cy = h * ((.755 if portrait else .795) if closing else (.246 if portrait else .272))
    unit = (.77 if closing else 1.) * scale

    def label(text, face, height, tracking, offset, width, colour="white"):
        gap = tracking*unit
        font = ImageFont.truetype(str(Path("C:/Windows/Fonts")/face), max(1, round(height*unit)))
        def length():
            return sum(font.getlength(ch) for ch in text) + gap*(len(text)-1)
        ratio = min(1., w*width/length())
        gap *= ratio
        font = font.font_variant(size=max(1, int(font.size*ratio)))
        x = cx-length()/2
        for ch in text:
            draw.text((round(x),round(cy+unit*offset)), ch, font=font, anchor="lm", fill=colour,
                      stroke_width=max(1,round(scale*.65)), stroke_fill=(8,28,40,65))
            x += font.getlength(ch) + gap

    label(lines[0], "segoeuib.ttf", 33, 10, -95, .76)
    label(lines[1], "segoeuib.ttf", 143, 4, 0, .855 if portrait else .72)
    label(lines[2], "segoeui.ttf", 29 if not closing else 35, 4, 101, .84)
    for sign in (-1,1):
        start = cx + sign*min(.34*w, 240*unit)
        end = start + sign*min(.064*w, 105*unit)
        draw.line((start,cy-95*unit,end,cy-95*unit), fill=(147,235,237,240),
                  width=max(1,round(3*scale)))
    canvas.save(path)


def align_clocks(cfg, paths):
    """The concat demuxer interprets every segment in the first stream's time base."""
    aligned = []
    for path in paths:
        def clock(source):
            streams = cfg.probe(source, "-select_streams", "v:0", "-show_entries", "stream=time_base")
            return Fraction(streams["streams"][0]["time_base"])
        if clock(path) == Fraction(1,30000):
            aligned.append(path)
            continue
        out = path.with_suffix(".30k.mp4")
        # Preserve frame timing, even on a 24 fps shot. Only retime the container ticks.
        if not out.exists():
            tmp = path.with_suffix(".remux.mp4")
            cfg.ff("-i",path,"-map","0:v:0","-c:v","copy","-video_track_timescale",30000,"-y",tmp)
            require(clock(tmp) == Fraction(1,30000), "Could not normalise video clock.")
            tmp.replace(out)
        aligned.append(out)
    return aligned


def artwork(cfg, name):
    """Custom title or credit art: one transparent PNG, or a folder of frames 0000.png, 0001.png at 30 fps."""
    path = (cfg.root/name).resolve()
    require(path.is_relative_to(cfg.root) and (path.is_file() or (path/"0000.png").is_file()),
            "Missing title or credit artwork.", "Give a PNG or a folder with 0000.png inside the data root.")
    first = path if path.is_file() else path/"0000.png"
    with Image.open(first) as image:
        return path, image.size


def budget(cfg, script, seconds, portrait):
    """Keep the delivery under a byte limit by capping the bitrate during the only encode."""
    limit = script.get("max_bytes", PORTRAIT_BYTES if portrait else None)
    require(limit is None or type(limit) is int and limit >= 1_000_000, "Use a whole number of bytes in max_bytes.")
    if not limit:
        return None, []
    # Short films never reach the limit. Stay within what an H.264 decoder accepts at 4K.
    rate = min(240_000_000, int(8*limit*.95/seconds)-256_000)
    require(rate > 200_000, "max_bytes is too small for this duration.")
    return limit, ["-maxrate", rate, "-bufsize", 2*rate]


def render(cat, data, folder):
    require((folder/"preview.json").exists() and load(folder/"preview.json")["plan"] == digest(data),
            "Review the matching preview first.")
    script = data["script"]
    cfg = cat.cfg
    final = folder/(data["edit"]+".mp4")
    if final.exists():
        return dict(video=str(final), reused=True)
    size = film.output_size(data)
    seconds = data["shots"][-1]["timeline_out_ms"]/1000
    intro, outro = folder/"title.png", folder/"credit.png"
    ridge = script.get("title_style") == "ridge"
    if "title_art" not in script:
        ridge_card(size, intro, script["title"]) if ridge else lettering(size, intro, script["title"])
    if "credit_art" not in script:
        if ridge and "end_card" in script:
            ridge_card(size, outro, script["end_card"], True)
        else:
            lettering(size, outro, script["credit"], True, script.get("credit_detail", ""))
    art = [[intro, False], [outro, False]]
    for i, name in enumerate(("title_art", "credit_art")):
        if name in script:
            path, dimensions = artwork(cfg, script[name])
            require(dimensions == size, f"{name} must match the output size {size[0]} x {size[1]}.")
            art[i] = [path, path.is_dir()]
    limit, cap = budget(cfg, script, seconds, size[1] > size[0])
    audio = mix(cat, data, folder)
    sources = film.clips(cat, data, original=True)
    if cfg.nvidia or any(s.get("kind") == "gopro_max" for s in data["shots"]):
        publish(folder/"render.json", dict(encoder=cfg.encode_args()[1], decoder="nvdec" if cfg.nvidia else "software",
                clips=[dict(shot=shot["shot_id"], cache=path.stem,
                            **cat.get("clip_verification", path.stem, {}))
                       for shot,path in zip(data["shots"], sources, strict=True)]))
    clips = align_clocks(cfg, sources)
    # The concat demuxer resets each segment to its exact edit duration.
    rows = ["ffconcat version 1.0"]
    for shot,path in zip(data["shots"],clips,strict=True):
        rows += [f"file '{path.name}'", f"duration {(shot['source_out_ms']-shot['source_in_ms'])/1000:.6f}"]
    listing = film.cache(cfg)/"film.ffconcat"
    publish(listing, "\n".join(rows)+"\n")
    title_at, title_end = script["title_time"]
    credit_at, credit_end = script.get("credit_time", [max(0, seconds-3.85), seconds-.14])
    require(0 <= title_at < title_end <= seconds and 0 <= credit_at < credit_end <= seconds,
            "Title and credit times must fit the film.")
    fade = script.get("end_fade", .55)
    contrast, saturation = script.get("grade", [1.025, 1.075])
    require(0 < fade < seconds and .5 <= contrast <= 1.5 and 0 <= saturation <= 2, "Invalid end_fade or grade.")
    def overlay(i, start, end):
        if art[i-2][1]:
            # Animated artwork carries its own fades. Only move it to the requested frame.
            return f"[{i}:v]format=rgba,setpts=PTS-STARTPTS+{round(start*30)}/30/TB[card{i}]"
        return (f"[{i}:v]format=rgba,fade=t=in:st={start}:d=0.27:alpha=1,"
                f"fade=t=out:st={end-.38}:d=0.38:alpha=1[card{i}]")
    ops = [f"[0:v]setpts=PTS-STARTPTS,fps=30:start_time=0,setsar=1,tpad=stop_mode=clone:stop_duration=0.1,trim=end_frame={round(seconds*30)},"
           f"scale={size[0]}:{size[1]}:out_range=tv,eq=contrast={contrast}:saturation={saturation}[base]",
           overlay(2, title_at, title_end), overlay(3, credit_at, credit_end),
           f"[base][card2]overlay={'eof_action=pass' if art[0][1] else 'shortest=1'}[main]",
           f"[main][card3]overlay={'eof_action=pass' if art[1][1] else 'shortest=1'},"
           f"fade=t=out:st={seconds-fade-.01}:d={fade},format=yuv420p[v]"]
    inputs = [part for path, moving in art for part in
              (("-framerate", 30, "-i", path/"%04d.png") if moving else ("-loop", 1, "-framerate", 30, "-i", path))]
    tmp = folder/"master.partial.mp4"
    cfg.ff(*cfg.decode_args(), "-f", "concat", "-safe", 1, "-i", listing, "-i", audio, *inputs,
           "-filter_complex_threads", 4, "-filter_complex", ";".join(ops), "-map", "[v]", "-map", "1:a:0",
           "-map_metadata", -1, "-metadata", f"title={script['name']}", "-metadata", f"comment={script['license']}",
           "-t", seconds, *cfg.encode_args(), *cap, "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac",
           "-b:a", "256k", "-movflags", "+faststart", "-y", tmp, timeout=3600)
    streams = cfg.probe(tmp)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    sound_stream = next(s for s in streams if s["codec_type"] == "audio")
    require(int(video["nb_frames"]) == round(seconds*30) and
            all(abs(float(s["start_time"])) < .001 for s in (video, sound_stream)),
            "Assembly timing mismatch. Check the first and last presentation timestamps.")
    size_bytes = tmp.stat().st_size
    require(not limit or size_bytes < limit, f"The file has {size_bytes} bytes and the limit is {limit}.",
            "Lower max_bytes a little in a new revision to tighten the bitrate.")
    tmp.replace(final)
    return dict(video=str(final), seconds=seconds, original=True, bytes=size_bytes)


def qa(cat, data, folder):
    output = folder/(data["edit"]+".mp4")
    cfg = cat.cfg
    streams = cfg.probe(output)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    a = next(s for s in streams if s["codec_type"] == "audio")
    seconds = data["shots"][-1]["timeline_out_ms"]/1000
    width,height = film.output_size(data)
    require((v["width"],v["height"]) == (width,height) and v["avg_frame_rate"]=="30/1"
            and v["codec_name"]=="h264" and a["codec_name"]=="aac" and int(a["sample_rate"])==RATE
            and a["channels"]==2 and abs(float(a["start_time"])-float(v["start_time"])) < .034
            and all(abs(float(s["duration"])-seconds)<.04 for s in (a,v)), "Output format or sync mismatch.")
    audio = np.frombuffer(cfg.ff("-i",output,"-map","0:a:0","-f","f32le","-"),np.float32)
    wanted = {}
    for s in data["shots"]:
        lo,hi = [round(s[k]*.03) for k in ("timeline_in_ms","timeline_out_ms")]
        for n in np.linspace(lo,hi-1,6 if height>width else 5).round().astype(int):
            wanted[n] = s["shot_id"]
    images,labels,black,freezes = [],[],[],[]
    last = None
    with tracking.video(output) as cap:
        count = 0
        while True:
            ok,frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (96,54), interpolation=cv2.INTER_LINEAR)
            if small.mean() < 5 and count < seconds*30-18:
                black.append(count)
            if last is not None and cv2.absdiff(last, small).mean()<.1:
                freezes.append(count)
            last = small
            if count in wanted:
                images.append(Image.fromarray(cv2.resize(frame,(360,640) if height>width else (640,360))[:,:,::-1]))
                labels.append(f"{wanted[count]}  {count/30:.2f}s")
            count += 1
    require(count==round(seconds*30) and len(images)==len(wanted),
            f"Decoded {count} of {round(seconds*30)} frames, {len(images)} of {len(wanted)} samples.")
    sheets = film.sheet(images, labels, height>width, folder, "output")
    report = dict(file=str(output), frames=count, size=[width,height], seconds=seconds, fps=30,
                  audio_duration=float(a["duration"]), audio_peak_dbfs=peak_db(audio),
                  rms_dbfs=rms_db(audio), black_frames=black, repeated_frames=freezes,
                  reviewed_samples=len(images), decoded_sheets=sheets, visual_review="pending", human_approval="pending")
    report["video_sha256"] = inventory.file_hash(output)
    retain_review(folder/"qa.json", report, report["video_sha256"])
    publish(folder/"qa.json", report)
    require(not any(b == a+1 for a,b in zip(freezes,freezes[1:])),
            "Consecutive repeated frames. Inspect the shot clock and decoded evidence.")
    require(report["audio_peak_dbfs"] < 0, f"Audio peaks at {report['audio_peak_dbfs']:+.2f} dBFS and can distort.",
            "Lower the mix and render a new revision.")
    return report
