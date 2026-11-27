"""Pipeline do Cortes AI: baixar -> transcrever -> escolher momentos -> cortar + legendar."""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")  # tiny | base | small | medium | large-v3
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
SUB_FONT = os.getenv("SUB_FONT", "Montserrat ExtraBold")  # cai p/ fonte padrão se não instalada

_whisper = None


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Clip:
    start: float
    end: float
    title: str
    reason: str
    score: float
    hashtags: list[str] = field(default_factory=list)
    caption: str = ""


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Falha em {cmd[0]}: {r.stderr[-1500:]}")


# ---------------------------------------------------------------- 1. download
def download(url: str, workdir: Path) -> Path:
    out = workdir / "source.%(ext)s"
    run([
        "yt-dlp", "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]/b",
        "--merge-output-format", "mp4", "--no-playlist", "-o", str(out), url,
    ])
    files = list(workdir.glob("source.*"))
    if not files:
        raise RuntimeError("Download não gerou arquivo.")
    return files[0]


def probe(video: Path) -> tuple[int, int, float]:
    r = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration", "-of", "json", str(video),
    ], capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    s = d["streams"][0]
    return int(s["width"]), int(s["height"]), float(d["format"]["duration"])


# ---------------------------------------------------------------- 2. transcrição
def load_audio(video: Path, sr: int = 16000) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def transcribe(video: Path, language: str | None) -> tuple[list[Segment], np.ndarray]:
    global _whisper
    from faster_whisper import WhisperModel

    if _whisper is None:
        _whisper = WhisperModel(WHISPER_MODEL, device="auto", compute_type="int8")
    audio = load_audio(video)
    segs, _info = _whisper.transcribe(
        audio, language=language or None, word_timestamps=True, vad_filter=True,
    )
    out = []
    for s in segs:
        words = [Word(w.start, w.end, w.word.strip()) for w in (s.words or []) if w.word.strip()]
        out.append(Segment(s.start, s.end, s.text.strip(), words))
    return out, audio


# ---------------------------------------------------------------- 3. melhores momentos
HOOK_WORDS = re.compile(
    r"\b(nunca|ningu[eé]m|segredo|verdade|incr[ií]vel|absurdo|olha|cara|mano|imagina|"
    r"dinheiro|milh[aã]o|erro|problema|melhor|pior|sempre|ningu[eé]m|polêmic|"
    r"why|never|secret|truth|money|crazy|insane)\b", re.I)


def _loudness_per_second(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    n = len(audio) // sr
    if n == 0:
        return np.zeros(1)
    rms = np.sqrt(np.mean(audio[: n * sr].reshape(n, sr) ** 2, axis=1) + 1e-9)
    return (rms - rms.mean()) / (rms.std() + 1e-9)


def pick_heuristic(segs: list[Segment], audio: np.ndarray, n: int,
                   min_len: float, max_len: float) -> list[Clip]:
    """Sem IA: pontua janelas por energia do áudio, ritmo de fala, ganchos e emoção."""
    loud = _loudness_per_second(audio)
    cands = []
    for i in range(len(segs)):
        text, j = "", i
        while j < len(segs) and segs[j].end - segs[i].start <= max_len:
            text += " " + segs[j].text
            dur = segs[j].end - segs[i].start
            if dur >= min_len:
                a, b = int(segs[i].start), max(int(segs[i].start) + 1, int(segs[j].end))
                energy = float(loud[a:b].mean()) if a < len(loud) else 0.0
                wps = len(text.split()) / dur
                hooks = len(HOOK_WORDS.findall(text))
                punct = text.count("!") + text.count("?")
                opener = 1.5 if HOOK_WORDS.search(segs[i].text) or "?" in segs[i].text else 0
                score = energy * 2 + wps + hooks * 0.8 + punct * 0.5 + opener
                cands.append((score, segs[i].start, segs[j].end, text.strip()))
            j += 1
    cands.sort(reverse=True)
    chosen: list[Clip] = []
    for score, s, e, text in cands:
        if any(not (e <= c.start or s >= c.end) for c in chosen):
            continue
        first = re.split(r"[.!?]", text)[0][:70]
        chosen.append(Clip(s, e, first or "Corte", "Alta energia/ritmo de fala", round(score, 2),
                           ["#cortes", "#viral", "#shorts"], text[:150]))
        if len(chosen) >= n:
            break
    return sorted(chosen, key=lambda c: c.start)


CLIP_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "title": {"type": "string"},
                    "reason": {"type": "string"},
                    "score": {"type": "number"},
                    "caption": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["start", "end", "title", "reason", "score", "caption", "hashtags"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}


def pick_with_claude(segs: list[Segment], n: int, min_len: float, max_len: float) -> list[Clip]:
    import anthropic

    client = anthropic.Anthropic()
    transcript = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in segs)
    prompt = f"""Você é um editor especialista em cortes virais para TikTok, Reels e Shorts.
Abaixo está a transcrição com timestamps (segundos). Escolha os {n} MELHORES momentos para virar cortes.

Critérios: gancho forte nos 3 primeiros segundos, ideia completa (começo, meio e fim), emoção, polêmica,
humor, frase de efeito ou ensinamento valioso. O corte deve fazer sentido sozinho, sem contexto.
Cada corte deve ter entre {min_len:.0f} e {max_len:.0f} segundos, começar e terminar em limites de frase
(use os timestamps dos segmentos) e não pode se sobrepor a outro.

Para cada corte devolva: start, end, title (título chamativo curto, em português), reason (por que vai viralizar),
score (0-10), caption (legenda para o post, 1-2 frases com gancho) e hashtags (5 a 8).

TRANSCRIÇÃO:
{transcript}"""

    with client.beta.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=64000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": CLIP_SCHEMA}},
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("Claude recusou a análise deste conteúdo.")
    text = "".join(b.text for b in msg.content if b.type == "text")
    data = json.loads(text)
    clips = []
    for c in data["clips"]:
        s, e = float(c["start"]), float(c["end"])
        if e - s < 3:
            continue
        clips.append(Clip(s, e, c["title"], c["reason"], c["score"], c["hashtags"], c["caption"]))
    return sorted(clips, key=lambda c: c.start)[:n]


# ---------------------------------------------------------------- 4. legenda + corte
def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h, m = int(t // 3600), int(t % 3600 // 60)
    return f"{h}:{m:02d}:{t % 60:05.2f}"


def build_ass(segs: list[Segment], clip: Clip, w: int, h: int, style: str) -> str:
    words = [wd for s in segs for wd in s.words if wd.end > clip.start and wd.start < clip.end]
    fs = int(h * (0.055 if h > w else 0.07))
    hi = {"amarelo": "&H0000FFFF", "verde": "&H0000FF66", "rosa": "&H00B469FF"}.get(style, "&H0000FFFF")
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{SUB_FONT},{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{max(3, fs // 12)},2,2,40,40,{int(h * 0.22)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    # agrupa em blocos de até 3 palavras (estilo "Hormozi"), destacando a palavra falada
    groups, cur = [], []
    for wd in words:
        if cur and (len(cur) >= 3 or wd.start - cur[-1].end > 0.6 or re.search(r"[.!?]$", cur[-1].text)):
            groups.append(cur)
            cur = []
        cur.append(wd)
    if cur:
        groups.append(cur)

    lines = []
    for g in groups:
        for k, wd in enumerate(g):
            st = wd.start - clip.start
            en = (g[k + 1].start if k + 1 < len(g) else wd.end) - clip.start
            parts = []
            for m, x in enumerate(g):
                t = x.text.upper().replace("{", "").replace("}", "")
                parts.append(f"{{\\c{hi}\\fscx110\\fscy110}}{t}{{\\r}}" if m == k else t)
            lines.append(f"Dialogue: 0,{_ass_time(st)},{_ass_time(en)},Main,,0,0,0,,{' '.join(parts)}")
    return head + "\n".join(lines) + "\n"


def render_clip(video: Path, segs: list[Segment], clip: Clip, out: Path,
                layout: str, color: str, src_w: int, src_h: int) -> None:
    if layout in ("crop", "blur"):
        ow, oh = 1080, 1920
        if layout == "blur":  # fundo desfocado + vídeo inteiro no meio
            vf = ("split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                  "boxblur=25:5[bg];[b]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
        else:  # corte central 9:16
            vf = "crop='min(iw,ih*9/16)':ih,scale=1080:1920"
    else:
        ow, oh = src_w - src_w % 2, src_h - src_h % 2
        vf = f"scale={ow}:{oh}"

    ass = out.with_suffix(".ass")
    ass.write_text(build_ass(segs, clip, ow, oh, color), encoding="utf-8")
    ass_esc = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    vf += f",ass='{ass_esc}'"
    run([
        "ffmpeg", "-y", "-ss", f"{clip.start:.2f}", "-i", str(video), "-t", f"{clip.end - clip.start:.2f}",
        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    ])
    srt = out.with_suffix(".srt")
    srt.write_text(build_srt(segs, clip), encoding="utf-8")


def build_srt(segs: list[Segment], clip: Clip) -> str:
    def ts(t: float) -> str:
        t = max(0.0, t)
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(t % 1 * 1000):03d}"
    out, i = [], 1
    for s in segs:
        if s.end > clip.start and s.start < clip.end:
            out.append(f"{i}\n{ts(s.start - clip.start)} --> {ts(min(s.end, clip.end) - clip.start)}\n{s.text}\n")
            i += 1
    return "\n".join(out)


# ---------------------------------------------------------------- orquestração
def process(job: dict, workdir: Path, update) -> list[dict]:
    o = job["options"]
    if job.get("upload"):
        video = Path(job["upload"])
    else:
        update("Baixando vídeo…", 5)
        video = download(job["url"], workdir)
    w, h, dur = probe(video)

    update("Transcrevendo áudio (Whisper)…", 20)
    segs, audio = transcribe(video, o.get("language"))
    if not segs:
        raise RuntimeError("Nenhuma fala detectada no vídeo.")
    (workdir / "transcript.json").write_text(
        json.dumps([s.__dict__ | {"words": [x.__dict__ for x in s.words]} for s in segs], ensure_ascii=False),
        encoding="utf-8")

    n, mn, mx = int(o.get("num_clips", 5)), float(o.get("min_len", 20)), float(o.get("max_len", 60))
    mx = min(mx, dur)
    mn = min(mn, mx)
    use_ai = o.get("use_ai", True) and (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
    if use_ai:
        update("Claude analisando os melhores momentos…", 50)
        try:
            clips = pick_with_claude(segs, n, mn, mx)
        except Exception as e:  # cai para heurística se a IA falhar
            update(f"IA indisponível ({e.__class__.__name__}); usando análise local…", 55)
            clips = pick_heuristic(segs, audio, n, mn, mx)
    else:
        update("Analisando energia e ritmo (modo local)…", 50)
        clips = pick_heuristic(segs, audio, n, mn, mx)

    results = []
    for i, c in enumerate(clips, 1):
        update(f"Renderizando corte {i}/{len(clips)}…", 60 + int(38 * (i - 1) / max(1, len(clips))))
        out = workdir / f"corte_{i:02d}.mp4"
        render_clip(video, segs, c, out, o.get("layout", "crop"), o.get("color", "amarelo"), w, h)
        results.append({
            "file": out.name, "srt": out.with_suffix(".srt").name,
            "start": round(c.start, 1), "end": round(c.end, 1), "title": c.title,
            "reason": c.reason, "score": c.score, "caption": c.caption, "hashtags": c.hashtags,
        })
    return results
