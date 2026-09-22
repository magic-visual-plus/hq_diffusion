"""Loopback-only web UI; long model operations run outside HTTP request threads."""

import io
import logging
import os
import secrets
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from hq_diffusion.data import IMAGE_SUFFIXES
from hq_diffusion.studio.engine import SD3Engine, read_image
from hq_diffusion.studio.translate import DefectTranslator


class Studio:
    def __init__(self, root, engine=None, translator=None):
        self.root = Path(root).resolve()
        self.engine = engine or SD3Engine()
        self.translator = translator or DefectTranslator()
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.job = None
        self.images = {}
        self.folder = ""
        self.results = {}
        self.token = secrets.token_urlsafe(32)

    def snapshot(self):
        with self.lock:
            return {
                "job": dict(self.job) if self.job else None,
                "model": self.engine.model_info,
                "folder": self.folder,
            }

    def start(self, kind, operation):
        with self.lock:
            if self.job and self.job["status"] == "running":
                raise ValueError("已有任务正在运行，请等待完成后再操作。")
            self.cancel.clear()
            job_id = secrets.token_hex(8)
            self.job = {
                "id": job_id,
                "kind": kind,
                "status": "running",
                "progress": 0,
                "message": "正在准备…",
                "result": None,
            }

        def progress(message, percent):
            with self.lock:
                self.job.update(message=message, progress=round(percent))

        def worker():
            try:
                result = operation(progress)
                with self.lock:
                    self.job.update(status="done", progress=100, message="已完成", result=result)
            except InterruptedError as error:
                with self.lock:
                    self.job.update(status="cancelled", message=str(error))
            except Exception as error:
                logging.exception("Studio %s failed", kind)
                message = str(error)
                if "out of memory" in message.lower():
                    message = "显存或内存不足。请重新加载模型，选择省显存模式，并将生成分辨率调到 512 或 256。"
                with self.lock:
                    self.job.update(status="error", message=message)

        threading.Thread(target=worker, daemon=True).start()
        return job_id


def create_app(root=None, engine=None, translator=None):
    studio = Studio(root or Path.cwd(), engine, translator)
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=64 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"]
    )
    app.extensions["studio"] = studio

    @app.before_request
    def protect_local_api():
        if request.path.startswith("/api/"):
            token = request.headers.get("X-Studio-Token") or request.args.get("token", "")
            if not secrets.compare_digest(token, studio.token):
                abort(403)
            origin = request.headers.get("Origin")
            if origin and origin != request.host_url.rstrip("/"):
                abort(403)

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'"
        )
        return response

    @app.errorhandler(ValueError)
    def bad_input(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(OSError)
    def file_error(error):
        return jsonify(error=f"无法读取这个位置：{error}"), 400

    @app.get("/")
    def index():
        return render_template("index.html", token=studio.token)

    @app.get("/api/state")
    def state():
        return jsonify(studio.snapshot())

    @app.get("/api/system")
    def system():
        import torch

        cuda = torch.cuda.is_available()
        return jsonify(
            cuda=cuda,
            torch=torch.__version__,
            device=torch.cuda.get_device_name(0) if cuda else "当前 Python 为 CPU 模式",
            default_output=str(studio.root / "outputs" / "studio"),
            default_translation=str(studio.root / "models" / "zh-en"),
            default_model=str(Path.home() / "Desktop" / "sd3_defect_model" / "sd3_defect_model"),
        )

    @app.get("/api/browse")
    def browse():
        path = Path(request.args.get("path") or studio.root).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("文件夹不存在。")
        children = []
        for child in path.iterdir():
            try:
                if child.is_dir():
                    children.append({"name": child.name, "path": str(child), "directory": True})
            except OSError:
                continue
        children.sort(key=lambda item: (not item["directory"], item["name"].lower()))
        shortcuts = [
            {"name": "项目目录", "path": str(studio.root)},
            {"name": "桌面", "path": str(Path.home() / "Desktop")},
            {"name": "用户目录", "path": str(Path.home())},
        ]
        if os.name == "nt":
            shortcuts += [
                {"name": f"{letter}: 盘", "path": f"{letter}:/"}
                for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ"
                if Path(f"{letter}:/").exists()
            ]
        return jsonify(
            path=str(path), parent=str(path.parent), entries=children, shortcuts=shortcuts
        )

    @app.post("/api/folder")
    def folder():
        data = request.get_json()
        path = Path(data.get("path", "")).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("请选择一个存在的图片文件夹。")
        paths = [
            p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if not paths:
            raise ValueError(
                "此文件夹没有 PNG、JPG、WEBP、BMP 或 TIFF 图片。请直接选择存放图片的那一层目录。"
            )
        images = {secrets.token_hex(8): p for p in paths}
        with studio.lock:
            studio.images = images
            studio.folder = str(path)
        return jsonify(
            path=str(path), images=[{"id": key, "name": p.name} for key, p in images.items()]
        )

    @app.get("/api/image/<image_id>")
    def image(image_id):
        with studio.lock:
            path = studio.images.get(image_id)
        if path is None:
            abort(404)
        picture = read_image(path)
        if request.args.get("thumbnail"):
            picture.thumbnail((160, 110))
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG")
        buffer.seek(0)
        return send_file(buffer, mimetype="image/png")

    @app.post("/api/load")
    def load():
        data = request.get_json()
        job_id = studio.start(
            "load",
            lambda progress: studio.engine.load(
                data.get("model_path", ""),
                data.get("memory_mode", "low"),
                progress,
            ),
        )
        return jsonify(job_id=job_id)

    @app.post("/api/translate")
    def translate():
        data = request.get_json()
        job_id = studio.start(
            "translate",
            lambda progress: studio.translator.translate(
                data.get("name", ""),
                data.get("model_dir") or studio.root / "models" / "zh-en",
                data.get("allow_download", False),
                progress,
            ),
        )
        return jsonify(job_id=job_id)

    @app.post("/api/generate")
    def generate():
        data = request.get_json()
        with studio.lock:
            image_path = studio.images.get(data.get("image_id"))
        if image_path is None:
            raise ValueError("请先选择一张图片。")
        output_dir = data.get("output_dir") or studio.root / "outputs" / "studio"

        def operation(progress):
            result = studio.engine.generate(image_path, data, output_dir, progress, studio.cancel)
            result_id = secrets.token_hex(8)
            with studio.lock:
                studio.results[result_id] = Path(result["path"])
            return {**result, "id": result_id, "source_name": image_path.name}

        return jsonify(job_id=studio.start("generate", operation))

    @app.post("/api/cancel")
    def cancel():
        with studio.lock:
            if (
                studio.job
                and studio.job["status"] == "running"
                and studio.job["kind"] == "generate"
            ):
                studio.cancel.set()
                studio.job["message"] = "正在取消，将在当前推理步骤结束后停止…"
        return jsonify(ok=True)

    @app.get("/api/result/<result_id>")
    def result(result_id):
        with studio.lock:
            path = studio.results.get(result_id)
        if path is None:
            abort(404)
        return send_file(
            path,
            mimetype="image/png",
            as_attachment=request.args.get("download") == "1",
            download_name=f"defect_{path.parent.name}.png",
        )

    return app
