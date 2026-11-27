"""Cortes AI — servidor local. Rode: python app.py  e abra http://localhost:8000"""
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import pipeline

BASE = Path(__file__).parent
JOBS_DIR = BASE / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()  # processa um vídeo por vez (Whisper/ffmpeg são pesados)

app = FastAPI(title="Cortes AI")


class JobIn(BaseModel):
    url: str
    num_clips: int = 5
    min_len: float = 20
    max_len: float = 60
    language: str | None = "pt"
    layout: str = "crop"      # crop | blur | original
    color: str = "amarelo"    # amarelo | verde | rosa
    use_ai: bool = True


def _start(job_id: str, job: dict) -> None:
    def update(msg, pct):
        job["status"], job["progress"] = msg, pct

    def worker():
        with LOCK:
            try:
                job["clips"] = pipeline.process(job, JOBS_DIR / job_id, update)
                update("Concluído", 100)
                job["done"] = True
            except Exception as e:
                traceback.print_exc()
                job["error"] = str(e)
                job["done"] = True

    threading.Thread(target=worker, daemon=True).start()


@app.post("/api/jobs")
def create_job(body: JobIn):
    job_id = uuid.uuid4().hex[:10]
    (JOBS_DIR / job_id).mkdir()
    job = {"id": job_id, "url": body.url, "options": body.model_dump(), "status": "Na fila…",
           "progress": 0, "clips": [], "done": False, "error": None}
    JOBS[job_id] = job
    _start(job_id, job)
    return {"id": job_id}


@app.post("/api/upload")
async def upload_job(file: UploadFile = File(...), num_clips: int = Form(5), min_len: float = Form(20),
                     max_len: float = Form(60), language: str = Form("pt"), layout: str = Form("crop"),
                     color: str = Form("amarelo"), use_ai: bool = Form(True)):
    job_id = uuid.uuid4().hex[:10]
    d = JOBS_DIR / job_id
    d.mkdir()
    dest = d / ("upload" + Path(file.filename or "v.mp4").suffix)
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    opts = dict(num_clips=num_clips, min_len=min_len, max_len=max_len, language=language or None,
                layout=layout, color=color, use_ai=use_ai)
    job = {"id": job_id, "url": file.filename, "upload": str(dest), "options": opts, "status": "Na fila…",
           "progress": 0, "clips": [], "done": False, "error": None}
    JOBS[job_id] = job
    _start(job_id, job)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job não encontrado")
    return {k: v for k, v in job.items() if k != "upload"}


@app.get("/api/ai-status")
def ai_status():
    import os
    return {"ai": bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))}


@app.get("/files/{job_id}/{name}")
def get_file(job_id: str, name: str, download: bool = False):
    p = (JOBS_DIR / job_id / name).resolve()
    if not p.is_relative_to(JOBS_DIR.resolve()) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=name if download else None)


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
