"""Follow a visual subject through a selected trim. No inference during planning."""
import math

import cv2
import numpy as np

from . import adaptive, camera, recap, tracking
from .core import SPHERICAL_KINDS, digest, require

SIDE = tracking.SIDE


def anchors(cat, asset, shot):
    guide = shot["guide"] or {}
    require(isinstance(guide,dict), "Use a tracking guide object.")
    lo, hi = shot["source_in_ms"], shot["source_out_ms"]
    if "box" in guide:
        view = guide.get("view", "flat" if asset["kind"] == "flat" else "down")
        t = lo+round(1000*guide.get("offset_s", 0))
        left, top, right, bottom = guide["box"]
        require(lo <= t < hi and 0 <= left < right <= 1000 and 0 <= top < bottom <= 1000
                and (view in camera.view_map(asset) or view=="down" and asset["kind"] in SPHERICAL_KINDS),
                "Invalid seed time, view or box in thousandths.")
        return [dict(t=t, view=view, box=guide["box"], confidence=1, visibility=1, subject="manual")]
    terms = guide.get("target","").lower().replace("_"," ").split()
    def eligible(s):
        # A cue can mention other people. The box belongs to the focal subject only.
        text = s["subject"].lower().replace("_"," ")
        return (lo <= s["t"] < hi and any(s["box"]) and s["box"] != [0,0,1000,1000]
                and s["visibility"] >= .35
                and s.get("framing_confidence",s["confidence"]) >= .55 and all(w in text for w in terms))
    result = [s for s in adaptive.items(cat,asset) if eligible(s)]
    require(result, "No supported target in this trim.",
            "Run general adaptive analysis on the range, change the target phrase or give a seed box.")
    return result


def map_rect(anchor, w, h):
    """Map a box from a rectilinear scout tile to the native downward tracking projection."""
    left, top, right, bottom = np.array(anchor["box"])/1000
    if anchor["view"] in ("flat","down"):
        return np.array([left*w,top*h,right*w,bottom*h])
    x,y = recap.side_map(SIDE,int(anchor["view"][1])-1)
    iy = np.linspace(top*179,bottom*179,7).round().astype(int)
    ix = np.linspace(left*319,right*319,7).round().astype(int)
    # side_map and the tracking proxy have different horizontal fields of view.
    scale = math.tan(math.radians(recap.FOV/4))/math.tan(math.radians(tracking.FOV/4))
    xs,ys = [np.clip((a[np.ix_(iy,ix)]-tracking.CENTRE)*scale+tracking.CENTRE,0,SIDE-1) for a in (x,y)]
    return np.array([xs.min(),ys.min(),xs.max(),ys.max()])


def locate(frame, template, predicted, lost):
    """Bounded multi-scale matching. Keep the template frozen while the subject is hidden."""
    h,w = frame.shape
    x,y = predicted
    th,tw = template.shape
    radius = min(max(h,w)*.38, max(22,tw*.8,th*.8)+lost*14)
    x0,y0 = max(0,int(x-tw/2-radius)),max(0,int(y-th/2-radius))
    crop = frame[y0:int(y+th/2+radius),x0:int(x+tw/2+radius)]
    best = None
    for scale in (.90,1.,1.10):
        sw,sh = round(tw*scale),round(th*scale)
        if min(sh,sw)<5 or sh>crop.shape[0] or sw>crop.shape[1]:
            continue
        pattern = cv2.resize(template,(sw,sh))
        if pattern.std() < 4:
            continue
        corr = cv2.matchTemplate(crop,pattern,cv2.TM_CCOEFF_NORMED)
        _,score,_,(u,v) = cv2.minMaxLoc(corr)
        center = np.array([x0+u+sw/2,y0+v+sh/2])
        score -= .13*np.linalg.norm(center-predicted)/radius
        if best is None or score > best[0]:
            best = (score,center,np.array([sw,sh]))
    return best if best and best[0] >= (.52 if lost else .41) else None


def follow(frames, seeds):
    """Track backwards into the lead-in as well as forwards from the first anchor."""
    stream = iter(frames)
    history = []
    for t, frame in stream:
        history.append((t, frame))
        if t+55 >= seeds[0]["t"]:
            break
        # Bound memory when a user supplies a very late anchor.
        if len(history)>60:
            history.pop(0)
    if not history:
        return
    import itertools
    pivot = history[-1][0]
    back = [(pivot-t,frame) for t,frame in reversed(history)]
    previous = list(track_forward(back,[dict(seeds[0], t=0)]))
    for t,*sample in reversed(previous):
        if t:
            yield [pivot-t,*sample]
    yield from track_forward(itertools.chain([history[-1]],stream),seeds)


def track_forward(frames, seeds):
    """Apply motion prediction, reject isolated distractors and re-anchor after occlusion."""
    template = center = None
    lost = index = 0
    velocity = np.zeros(2)
    for t, frame in frames:
        h,w = frame.shape
        seed = None
        while index<len(seeds) and seeds[index]["t"] <= t+55:
            seed = seeds[index]
            index += 1
        score = 0
        if seed:
            rect = map_rect(seed,w,h)
            pos, extent = (rect[:2]+rect[2:])*.5,rect[2:]-rect[:2]
            if min(extent)>=6 and (center is None or np.linalg.norm(pos-center)<.32*max(w,h) or lost>=6):
                center,size,score = pos,extent,seed.get("framing_confidence",seed["confidence"])
                velocity *= 0
                template = None
        if center is None:
            continue
        if not score and template is not None:
            hit = locate(frame,template,center+velocity*min(3,lost+1),lost)
            if hit:
                score,pos,size = hit
                velocity = velocity*.45+(pos-center)*.55/(lost+1)
                center = pos
        if not score:
            lost += 1
            continue
        left,top = np.maximum(0,(center-size/2).round().astype(int))
        right,bottom = (center+size/2).round().astype(int)
        patch = frame[top:bottom,left:right]
        if template is None or score >= .63:
            template = patch.copy()
        lost = 0
        yield [t,*map(float,center),*map(float,size),float(score)]


def proxy(cat, asset, lo, hi):
    """Reuse the same local tracking video for new crops and alternative targets."""
    cfg = cat.cfg
    key = digest("follow-1",recap.visual_key(asset),lo,hi,SIDE,tracking.FOV)
    key = camera.preview_key(asset, key)
    folder = cfg.root/"cache"/"follow"
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(camera.tracking_video_key(cfg, asset, key)+".mp4")
    if path.exists():
        return path
    tmp = path.with_suffix(".partial.mp4")
    if asset["kind"] in SPHERICAL_KINDS:
        keys = [dict(t=t/1000,pitch=-90,yaw=0,fov=tracking.FOV) for t in (lo,hi)]
        camera.native(cfg,asset,"reframe-clip",tmp,keys,size=(SIDE,SIDE))
    else:
        width,height = camera.fit_size(*camera.size(asset),SIDE,SIDE)
        cfg.ff(*cfg.decode_args(),"-ss",lo/1000,"-i",asset["path"],"-t",(hi-lo)/1000,
               "-an","-vf",f"fps=12,scale={width}:{height},setsar=1",*cfg.encode_args(),
               "-pix_fmt","yuv420p","-y",tmp)
    tmp.replace(path)
    return path


def frames(path,lo,hi):
    with tracking.video(path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1,round(fps/12))
        i = 0
        while cap.grab():
            t = lo+round(i*1000/fps)
            if t >= hi:
                break
            if i%step == 0:
                ok, image = cap.retrieve()
                require(ok,"Tracking decode failed.")
                yield t,image
            i += 1


def angles(hit):
    t,x,y,w,h,score = hit
    pts = tracking.bearings([(x,y),(x-w/2,y),(x+w/2,y),(x,y-h/2),(x,y+h/2)])
    yaw = math.degrees(math.atan2(pts[0,0],pts[0,1]))
    pitch = math.degrees(math.asin(-pts[0,2]))
    radius = math.degrees(math.acos(float(np.clip((pts[1:]@pts[0]).min(),-1,1))))
    return [t,yaw,pitch,radius,score]


def measure(cat,asset,shot,seeds):
    lo,hi = shot["source_in_ms"],shot["source_out_ms"]
    key = digest("subject-2",recap.visual_key(asset),lo,hi,seeds)
    key = camera.preview_key(asset, key)
    saved = cat.get("follow_track",key)
    if saved is not None:
        return saved
    path = proxy(cat,asset,lo,hi)
    # Prefer the connected body over a partial horizon tile for close snow selfies.
    snow = asset["kind"] in SPHERICAL_KINDS and all(s.get("mount")=="selfie" and "skier" in s["subject"].lower() and
            ("ski" in s.get("activity","") or s.get("depth") or s.get("spray")) for s in seeds)
    samples = []
    if snow:
        for t,frame in frames(path,lo,hi):
            fit = tracking.subject(frame)
            if fit and fit[-1] >= .4:
                yaw,pitch,fov,score = fit
                radius = math.degrees(2*math.atan(math.tan(math.radians(fov/4))*9/16))
                samples.append([t,yaw,float(pitch),radius,score])
    if len(samples) < 3:
        gray = ((t,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)) for t,im in frames(path,lo,hi))
        samples = list(follow(gray,seeds))
        if asset["kind"] in SPHERICAL_KINDS:
            samples = [angles(s) for s in samples]
        snow = False
    require(samples, "Target could not be located.", "Choose another seed or trim.")
    saved = dict(samples=samples, snow=snow)
    cat.put("follow_track",key,saved)
    return saved


def smooth(samples, times, spherical):
    raw = np.array(samples,dtype=float)
    if spherical:
        raw[:,1] = np.unwrap(raw[:,1],period=360)
    points = []
    for t in times:
        ix = np.searchsorted(raw[:,0],t)
        if 0 < ix < len(raw) and raw[ix,0]-raw[ix-1,0] > 420 and t < raw[ix,0]-140:
            # Hold the last reliable pose through a long interruption.
            points.append(raw[ix-1,1:-1])
            continue
        nearest = np.argmin(abs(raw[:,0]-t))
        dt = raw[:,0]-raw[nearest,0]
        weights = raw[:,-1]*np.exp(-.5*(dt/155)**2)
        point = np.average(raw[:,1:-1],axis=0,weights=weights)
        points.append(point)
    return np.array(points)


def spherical(samples, times, portrait, snow):
    points = smooth(samples,times,True)
    yaw,pitch,radius = points.T
    duration = np.diff(times)/1000
    # Compare compositions using angular coverage, motion and zoom.
    factor = 9/16 if portrait else 16/9
    half = np.minimum(145, radius+7)
    need = np.degrees(4*np.arctan(np.tan(np.radians(half/2))*factor))
    need = np.maximum(need,2*radius+12 if not snow else 0)
    if snow:
        need = np.clip(need,110 if portrait else 174,142 if portrait else 238)
    else:
        need = np.clip(need,65 if portrait else 98,155 if portrait else 212)
    candidates = []
    for name,prediction,margin in [("steady",0,8),("lead",.12,3),("wide",.06,16)]:
        path = points.copy()
        for i in (0,1):
            speed = np.gradient(points[:,i],times/1000)
            path[:,i] += np.clip(speed*prediction,-8,8)
        path[:,1] = np.clip(path[:,1],-85,80)
        path[:,2] = np.minimum(need+margin,245 if not portrait else 160)
        for i,dt in enumerate(duration,1):
            rates = np.array([105,65,30])*dt
            path[i] = path[i-1]+np.clip(path[i]-path[i-1],-rates,rates)
        # Test each observation between camera keys, including yaw wrap.
        observed = np.asarray(samples,float)
        projected = np.column_stack([np.interp(observed[:,0],times,ch) for ch in path.T])
        error = np.hypot((observed[:,1]-projected[:,0]+180)%360-180,observed[:,2]-projected[:,1])
        half_height = np.degrees(2*np.arctan(np.tan(np.radians(projected[:,2]/4))/factor))
        coverage = half_height if snow else np.minimum(projected[:,2]/2,half_height)
        miss = np.maximum(0,error+observed[:,3]-coverage)
        pan = np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
        cost = float(np.mean(miss)*6+np.max(miss)+np.mean(pan)*.18+np.mean(path[:,2])*.07)
        candidates.append((cost,name,path,float(np.mean(miss>3))))
    cost,name,path,clipped = min(candidates,key=lambda x:x[0])
    keys = [dict(offset_ms=int(t-times[0]),**tracking.aim(p)) for t,p in zip(times,path)]
    return keys,dict(composition=name, scores={n:round(c,3) for c,n,_,_ in candidates},
                     estimated_clipping=round(clipped,3))


def flat(asset,samples,times,portrait,wider=False):
    """Largest moving rectangle at delivery aspect. Fall back to fit for an oversized target."""
    w,h = camera.fit_size(*camera.size(asset),SIDE,SIDE)
    aspect = 9/16 if portrait else 16/9
    rw,rh = min(1.,h*aspect/w),min(1.,w/aspect/h)
    points = smooth(samples,times,False)
    centers = np.clip(points[:,:2]/[w,h],[rw/2,rh/2],[1-rw/2,1-rh/2])
    raw = np.asarray(samples)
    predicted = np.column_stack([np.interp(raw[:,0],times,x) for x in centers.T])
    needed = abs(predicted-raw[:,1:3]/[w,h])+raw[:,3:5]/[2*w,2*h]*(1.15 if wider else 1.)
    if np.any(needed>[rw/2+.001,rh/2+.001]):
        return "fit"
    return dict(width=rw,height=rh,centers=[[int(t-times[0]),float(x),float(y)] for t,(x,y) in zip(times,centers)])


def crop_filter(framing):
    if not isinstance(framing,dict):
        return ""
    points = framing["centers"]
    def expression(axis,extent,dimension):
        # Piecewise linear interpolation using bounded ramps.
        expr = f"{points[0][axis]-extent/2:.8f}"
        for a,b in zip(points,points[1:]):
            delta = b[axis]-a[axis]
            if abs(delta)>1e-8:
                expr += f"{delta:+.8f}*clip((t*1000-{a[0]})/{b[0]-a[0]},0,1)"
        return f"'{dimension}*({expr})'"
    w,h = framing["width"],framing["height"]
    return f"setpts=PTS-STARTPTS,crop=iw*{w}:ih*{h}:{expression(1,w,'iw')}:{expression(2,h,'ih')},"


def direct(cat,asset,shot,portrait,wider=False):
    seeds = anchors(cat,asset,shot)
    data = measure(cat,asset,shot,seeds)
    samples = data["samples"]
    lo,hi = shot["source_in_ms"],shot["source_out_ms"]
    times = np.linspace(lo,hi,min(64,max(3,round((hi-lo)/200)+1))).round().astype(int)
    gap = int(max(np.diff([lo,*[s[0] for s in samples],hi])))
    review = dict(target=seeds[0]["subject"], anchors=len(seeds), largest_gap_ms=gap,
                  method="snow" if data["snow"] else "template", review=gap>550)
    if asset["kind"] in SPHERICAL_KINDS:
        keys, facts = spherical(samples,times,portrait,data["snow"])
        review.update(facts)
        review["review"] |= facts["estimated_clipping"]>.05
        shot.update(keyframes=keys,ease="linear")
    else:
        shot["framing"] = flat(asset,samples,times,portrait,wider) if gap<=550 else "fit"
        review["review"] |= shot["framing"]=="fit"
    shot.update(tracking=review,measurements=len(samples))
