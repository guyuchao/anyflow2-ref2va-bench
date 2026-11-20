"""Media presentation helpers extracted from yiren release 24b0501; algorithm unchanged."""
import base64
import json
import os
import re
import subprocess
import time

def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def read_frames(path):
    import cv2
    cap, fs = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return fs


def prep_image(src, dst):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf",
                        "scale='min(768,iw)':'min(768,ih)':force_original_aspect_ratio=decrease", "-q:v", "3", dst], check=True)
    return dst


def prep_video(src, dst, start, end, keep_audio):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        if start is not None:
            cmd += ["-ss", str(start)]
        if end is not None:
            cmd += ["-to", str(end)]
        cmd += ["-i", src, "-vf", "scale='min(640,iw)':'min(640,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-crf", "26", "-preset", "veryfast"]
        cmd += ["-c:a", "aac", "-b:a", "64k"] if keep_audio else ["-an"]
        subprocess.run(cmd + [dst], check=True)
    return dst


def ref_parts(cfg, c):
    """Ordered reference media as OpenAI content parts, each preceded by a text label."""
    inp, row = c["sample"]["inputs"], c["row"]
    parts, base, cache = [], f"{cfg['omnivbench_root']}/{c['base']}", cfg["cache"]
    for i, p in enumerate(inp.get("image", []), 1):
        dst = prep_image(f"{base}/{p}", f"{cache}/ref/{c['id']}/img{i}.jpg")
        parts += [{"type": "text", "text": f"[Reference Image {i}]"},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(dst)}}]
    vids = [a for a in row["reference_assets"] if a["type"] == "video"]
    for i, p in enumerate(inp.get("video", []), 1):
        a = vids[i - 1] if i - 1 < len(vids) else {}
        dst = prep_video(f"{base}/{p}", f"{cache}/ref/{c['id']}/vid{i}.mp4", a.get("start_sec"), a.get("end_sec"), bool(a.get("use_audio")))
        parts += [{"type": "text", "text": f"[Reference Video {i}]"},
                  {"type": "image_url", "image_url": {"url": "data:video/mp4;base64," + b64(dst)}}]
    return parts


def instruction_text(c):
    t = f"INSTRUCTION:\n{c['sample']['inputs']['text_en']}"
    m = c["sample"]["inputs"].get("reference_mapping")
    if m:
        t += "\n\nREFERENCE ROLE ANNOTATIONS:\n" + json.dumps(m, ensure_ascii=False)
    return t


def extract_json(s):
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    return json.loads(s[i:j + 1])


def call(cl, model, parts, retries=6):
    for k in range(retries):
        try:
            r = cl.chat.completions.create(model=model, temperature=0, max_tokens=16000,
                                           messages=[{"role": "user", "content": parts}])
            return extract_json(r.choices[0].message.content)
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(min(60, 3 * 2 ** k))


def frame_parts(cfg, vid, key, n=8):
    """n evenly spaced full-resolution frames of the generated video, as labelled image parts."""
    d = f"{cfg['cache']}/frames/{key}"
    if not os.path.exists(f"{d}/f{n}.jpg"):
        os.makedirs(d, exist_ok=True)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", vid],
                                   capture_output=True, text=True, check=True).stdout)
        for i in range(1, n + 1):
            t = dur * (i - 0.5) / n
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", vid, "-frames:v", "1", "-q:v", "2", f"{d}/f{i}.jpg"], check=True)
    parts = []
    for i in range(1, n + 1):
        parts += [{"type": "text", "text": f"[Generated video frame {i}/{n}, full resolution]"},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(f"{d}/f{i}.jpg")}}]
    return parts
