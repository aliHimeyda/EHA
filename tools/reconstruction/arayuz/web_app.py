"""Yerel arayüz: fotoğrafları yükle, seçilen sürümleri çalıştır, 3B sonucu aç.

Yalnız bu bilgisayarda çalışır (127.0.0.1). Ek paket gerekmez. Fotoğraflar ve sonuçlar `out/arayuz/<iş>/` altına yazılır.
İşler GPU'yu paylaştığı için sırayla çalışır.

Başlatma (Windows host, repo kökünde):  .venv\\Scripts\\python.exe tools\\reconstruction\\arayuz\\web_app.py
Sonra tarayıcıda: http://127.0.0.1:8770
"""

from __future__ import annotations

import base64
import json
import mimetypes
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[2]
OUT = DEV / "out" / "arayuz"
PYTHON = Path(sys.executable)
PORT = 8770
SLOTS = ("front", "right_45", "left_45", "right_90", "left_90", "below")
VERSIONS = ("v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v17.2", "v17.3", "v20")
EXT = {"image/jpeg": ".jpg", "image/png": ".png"}
MAX_PHOTO_BYTES = 30 * 1024 * 1024

jobs: dict[str, dict] = {}
work: queue.Queue = queue.Queue()
lock = threading.Lock()


def worker() -> None:
    while True:
        job_id, version = work.get()
        job = jobs[job_id]
        run = job["runs"][version]
        run["status"] = "running"
        started = time.time()
        out_dir = OUT / job_id / version
        proc = subprocess.run([str(PYTHON), "-X", "utf8", str(HERE / "run_job.py"), version,
                               str(OUT / job_id / "photos"), str(out_dir)],
                              cwd=str(DEV), capture_output=True, text=True, encoding="utf-8", errors="replace")
        result_file = out_dir / "result.json"
        result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
        with lock:
            run["seconds"] = round(time.time() - started, 1)
            run["status"] = "done" if result.get("ok") else "error"
            run["message"] = result.get("message") or (proc.stderr or "")[-800:] or "Bilinmeyen hata"
            if result.get("ok"):
                run["url"] = f"/out/{job_id}/{version}/head_360.html"
        work.task_done()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # konsolu kirletme
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path.startswith("/api/job/"):
            job = jobs.get(self.path.rsplit("/", 1)[-1])
            if job is None:
                self._json(404, {"error": "İş bulunamadı"})
            else:
                with lock:
                    self._json(200, job)
        elif self.path.startswith("/out/"):
            target = (OUT / self.path[len("/out/"):].split("?")[0]).resolve()
            if not target.is_relative_to(OUT.resolve()) or not target.is_file():
                self._send(404, b"yok", "text/plain")
            else:
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if ctype.startswith("text/"):
                    ctype += "; charset=utf-8"
                self._send(200, target.read_bytes(), ctype)
        else:
            self._send(404, b"yok", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self._send(404, b"yok", "text/plain")
            return
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            versions = [v for v in data.get("versions", []) if v in VERSIONS]
            photos = data.get("photos", {})
            missing = [s for s in ("front", "right_45", "left_45") if s not in photos]
            if missing or not versions:
                self._json(400, {"error": "Ön, sağ 45 ve sol 45 fotoğrafları ile en az bir sürüm gerekli."})
                return
            job_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            photo_dir = OUT / job_id / "photos"
            photo_dir.mkdir(parents=True)
            for slot, url in photos.items():
                match = re.match(r"data:(image/(?:jpeg|png));base64,(.*)$", url or "", re.S)
                if slot not in SLOTS or not match:
                    self._json(400, {"error": f"{slot}: yalnız JPG veya PNG"})
                    return
                raw = base64.b64decode(match.group(2))
                if len(raw) > MAX_PHOTO_BYTES:
                    self._json(400, {"error": f"{slot}: dosya çok büyük"})
                    return
                (photo_dir / f"{slot}{EXT[match.group(1)]}").write_bytes(raw)
            with lock:
                jobs[job_id] = {"id": job_id, "photos": sorted(photos),
                                "runs": {v: {"status": "queued"} for v in versions}}
            for v in versions:
                work.put((job_id, v))
            self._json(200, {"id": job_id})
        except Exception as error:
            self._json(500, {"error": str(error)})


def main() -> int:
    if not PYTHON.exists():
        print("Sanal ortam bulunamadı:", PYTHON)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=worker, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Arayüz hazır: http://127.0.0.1:{PORT}   (kapatmak için Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
