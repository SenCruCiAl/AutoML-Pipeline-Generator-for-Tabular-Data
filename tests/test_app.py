"""Check what the web page is given, and that bad requests are explained."""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import app  # noqa: E402

CSV = "x,name,label\n" + "".join(f"{i % 2 + i / 1000},n{i},{'yes' if i % 2 else 'no'}\n" for i in range(60))


@pytest.fixture
def post(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "ROOT", tmp_path)  # keep the test's model out of models/
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(path, body, **headers):
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}{path}",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"} | headers,
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, [json.loads(line) for line in response]
        except urllib.error.HTTPError as error:
            return error.code, [json.loads(error.read())]

    yield send
    server.shutdown()


def test_preview_marks_which_columns_can_be_predicted(post):
    status, [result] = post("/api/preview", {"csv": CSV})
    assert status == 200 and result["rows"] == 60
    assert [column["usable"] for column in result["columns"]] == [False, False, True]


def test_training_streams_every_model_then_the_winner(post, tmp_path):
    status, messages = post("/api/train", {"csv": CSV, "target": "label"})
    assert status == 200
    assert messages[0]["start"]["positive"] == "yes"
    scores = {m["model"]["model"]: m["model"]["cv_mean_f1"] for m in messages[1:-1]}
    final = messages[-1]["final"]
    assert len(scores) == 5 and scores[final["model"]] == max(scores.values())
    assert sum(map(sum, final["confusion"])) == messages[0]["start"]["test_rows"]
    assert (tmp_path / "models" / "best_model.pkl").exists()


@pytest.mark.parametrize(
    "path,body,headers,status,message",
    [
        ("/api/preview", {"csv": " "}, {}, 400, "empty"),
        ("/api/train", {"csv": CSV, "target": "name"}, {}, 400, "60 different values"),
        ("/api/train", {"csv": CSV, "target": "nope"}, {}, 400, "not found"),
        ("/api/preview", {"csv": CSV}, {"Content-Type": "text/plain"}, 415, "JSON"),
        ("/api/preview", {"csv": CSV}, {"Host": "evil.example"}, 404, "Not found"),
    ],
)
def test_bad_requests_are_explained(post, path, body, headers, status, message):
    got, [result] = post(path, body, **headers)
    assert got == status and message in result["error"]


def test_only_one_training_at_a_time(post):
    with app.training:
        assert post("/api/train", {"csv": CSV, "target": "label"})[0] == 409
