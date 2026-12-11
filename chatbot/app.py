"""Flask web server for UNAI Chatbot.

Run `python chatbot/app.py` and open http://127.0.0.1:8000.
"""

from __future__ import annotations

import os

from flask import Flask, jsonify, request, send_from_directory

try:  # package mode (python -m chatbot.app)
    from .config import WEB_DIR
    from .engine import UNAIChatbot
except ImportError:  # script mode (python chatbot/app.py)
    from config import WEB_DIR
    from engine import UNAIChatbot

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
bot = UNAIChatbot()


@app.after_request
def add_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "unai_virtual.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(bot.status())


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify(bot.status())


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", ""))
    session_id = str(payload.get("session_id") or request.remote_addr or "web")
    try:
        result = bot.ask(message, session_id=session_id)
    except Exception as exc:  # isolate per-request failures from crashing the server
        app.logger.exception("Gagal memproses pertanyaan")
        return jsonify({"reply": "Maaf, terjadi kesalahan saat memproses pertanyaan Anda.",
                        "type": "error", "error": str(exc)}), 500
    return jsonify(result.to_dict())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"\n[web] Website & Chatbot UNAI aktif di: http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
