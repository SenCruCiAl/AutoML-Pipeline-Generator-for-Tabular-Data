"""Local web interface. Run `python src/app.py` and open http://127.0.0.1:8060."""

from __future__ import annotations

import argparse
import io
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

from data_loader import MAX_CLASSES, DataLoader
from evaluator import ModelEvaluator, f1_settings
from model_generator import get_model_configs
from utils import ensure_directories, setup_logging

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
PAGES = {
    "/": (ROOT / "web" / "index.html", "text/html"),
    "/sample.csv": (ROOT / "data" / "breast_cancer.csv", "text/csv"),
}
MAX_BODY = 20 * 1024 * 1024
MAX_ROWS = 10_000  # larger files take too long to wait for in a browser
training = threading.Lock()


def csv_text(request: dict) -> str:
    """Return the request's CSV, checking it is usable here."""
    text = request.get("csv")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The file is empty.")
    return text


def preview(request: dict) -> dict:
    """Describe the columns, so the page can show which ones can be predicted."""
    data = pd.read_csv(io.StringIO(csv_text(request)))
    if len(data) > MAX_ROWS:
        raise ValueError(f"The file has {len(data):,} rows. This page handles {MAX_ROWS:,}; use src/main.py for more.")
    distinct = data.nunique()
    return {
        "rows": len(data),
        "columns": [
            {"name": str(name), "distinct": int(distinct[name]), "usable": bool(2 <= distinct[name] <= MAX_CLASSES)}
            for name in data.columns
        ],
        "sample": data.head(6).astype(object).where(data.head(6).notna(), "").astype(str).to_numpy().tolist(),
    }


def train(request: dict) -> Iterator[dict]:
    """Yield a start message, one message per finished model, then the final check of the winner."""
    data = DataLoader(io.StringIO(csv_text(request)), str(request.get("target"))).prepare_data()
    configs = get_model_configs()
    classes = sorted(data.y_train.unique())
    positive = f1_settings(classes).get("pos_label")
    yield {
        "start": {
            "models": list(configs),
            "train_rows": len(data.X_train),
            "test_rows": len(data.X_test),
            "positive": None if positive is None else str(positive),
        }
    }
    results = []
    for record, model in ModelEvaluator().iter_models(
        configs, data.preprocessor, data.X_train, data.y_train, data.X_test, data.y_test
    ):
        results.append((record, model))
        yield {"model": record}

    record, best = max(results, key=lambda result: result[0]["cv_mean_f1"])
    ensure_directories(ROOT / "models")
    joblib.dump(best, ROOT / "models" / "best_model.pkl")
    yield {
        "final": {
            "model": record["model"],
            "classes": [str(label) for label in best.classes_],
            "confusion": confusion_matrix(data.y_test, best.predict(data.X_test), labels=best.classes_).tolist(),
        }
    }


class Handler(BaseHTTPRequestHandler):
    """Serve the page and two JSON endpoints, to this computer only."""

    def reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status: int, data: dict) -> None:
        self.reply(status, json.dumps(data).encode(), "application/json")

    def is_local(self) -> bool:
        """Refuse other sites that point their own domain name at this server."""
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self) -> None:
        page = PAGES.get(self.path.split("?")[0])
        if page is None or not self.is_local():
            return self.reply_json(404, {"error": "Not found."})
        self.reply(200, page[0].read_bytes(), page[1])

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.path not in ("/api/preview", "/api/train") or not self.is_local():
            return self.reply_json(404, {"error": "Not found."})
        if self.headers.get_content_type() != "application/json":
            return self.reply_json(415, {"error": "Send JSON."})
        if length > MAX_BODY:
            self.close_connection = True
            return self.reply_json(413, {"error": "The file is too large. The limit is 20 MB."})
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Send a JSON object.")
            if self.path == "/api/preview":
                return self.reply_json(200, preview(request))
            if not training.acquire(blocking=False):
                return self.reply_json(409, {"error": "Another comparison is still running. Wait for it to finish."})
            try:
                # Threads, not worker processes: those hold about 3 GB on 16 cores and can be killed midway.
                with joblib.parallel_config(backend="threading"):
                    self.stream(train(request))
            finally:
                training.release()
        except ConnectionError:
            LOGGER.info("The page was closed, so the comparison stopped.")
        except ValueError as error:  # includes unreadable JSON and CSV
            self.reply_json(400, {"error": str(error)})
        except Exception:
            LOGGER.exception("Request failed")
            self.reply_json(500, {"error": "Something went wrong. The terminal shows the details."})

    def stream(self, messages: Iterator[dict]) -> None:
        """Send one JSON line per message. The first is read before the headers, so bad data still gets a 400."""
        first = next(messages)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(json.dumps(first).encode() + b"\n")
        try:
            for message in messages:
                self.wfile.write(json.dumps(message).encode() + b"\n")
        except ConnectionError:
            raise
        except Exception:
            LOGGER.exception("Training failed")
            self.wfile.write(b'{"error": "Training stopped. The terminal shows the details."}\n')

    def log_message(self, *args) -> None:
        LOGGER.debug(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8060)
    port = parser.parse_args().port
    setup_logging()
    LOGGER.info("Open http://127.0.0.1:%s  (Ctrl+C to stop)", port)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
