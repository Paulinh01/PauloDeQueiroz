#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -r requirements.txt; }
.venv/bin/pip install -qU yt-dlp
( sleep 3; xdg-open http://localhost:8000 2>/dev/null || open http://localhost:8000 ) &
.venv/bin/python app.py
