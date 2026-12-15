"""Chương trình trực trên laptop (training/registration/laptop_agent.py) với một thư mục instance tạm
thay cho Pi và một script train giả (không cần GPU, torch hay Pi)."""
import json
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "registration"))

import laptop_agent as LA  # noqa: E402

FAKE_TRAIN = textwrap.dedent('''
    import argparse, json, os, sys, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--request-id"); ap.add_argument("--instance")
    a, _ = ap.parse_known_args()
    mode = os.environ["FAKE_MODE"]
    st = {"state": "running", "generation": "g_fake", "request_id": a.request_id, "items": ["vat_001"],
          "started_at": "2026-12-08T10:00:00+07:00", "progress": {"percent": 30}}
    def write(d):
        p = os.path.join(a.instance, "tray_models", "train_status.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(d, open(p, "w", encoding="utf-8"))
        json.dump(d, open(os.environ["FAKE_LAST"], "w", encoding="utf-8"))
    write(st)
    if mode == "ok":
        write(dict(st, state="done", reason="Đạt", progress={"percent": 100}))
    elif mode == "crash":
        print("numpy.core._exceptions._ArrayMemoryError: MemoryError: Unable to allocate 7.32 MiB", flush=True)
        sys.exit(1)
    elif mode == "sleep":
        time.sleep(120)
''')


@pytest.fixture()
def agent(tmp_path, monkeypatch):
    state = tmp_path / "state"
    inst = tmp_path / "instance"
    (inst / "tray_models").mkdir(parents=True)
    fake = tmp_path / "fake_train.py"
    fake.write_text(FAKE_TRAIN, encoding="utf-8")
    for name, value in {"STATE": state, "AGENT_FILE": state / "agent.json", "LOG_FILE": state / "agent.log",
                        "LAST_STATUS": state / "last_status.json", "PENDING": state / "pending_push.json",
                        "TRAIN": fake}.items():
        monkeypatch.setattr(LA, name, value)
    monkeypatch.setattr(LA, "keep_awake", lambda on: None)
    monkeypatch.setattr(LA, "gpu_name", lambda: "GPU giả")
    monkeypatch.setattr(LA, "on_battery", lambda: False)
    monkeypatch.setenv("FAKE_LAST", str(state / "last_status.json"))
    state.mkdir()
    args = SimpleNamespace(instance=str(inst), host="pi", workers=1, poll=0.1, poll_busy=0.1, train_args=[],
                           allow_battery=False)
    a = LA.Agent(args)
    a.inst = inst

    def request(rid, **kw):
        (inst / "tray_models" / "train_request.json").write_text(
            json.dumps(dict({"id": rid, "requested_at": "x", "requested_by": "admin"}, **kw)), encoding="utf-8")

    def status():
        return json.loads((inst / "tray_models" / "train_status.json").read_text(encoding="utf-8"))

    def run_until(cond, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            a.tick()
            if cond():
                return True
            time.sleep(0.2)
        return False

    a.request, a.status, a.run_until = request, status, run_until
    yield a
    if a.proc is not None:
        LA.kill_tree(a.proc)


def test_idle_heartbeat_and_no_request(agent):
    agent.tick()
    hb = json.loads((agent.inst / "tray_models" / "laptop_agent.json").read_text(encoding="utf-8"))
    assert hb["gpu"] == "GPU giả" and hb["busy"] is False and hb["last_seen"]
    assert agent.proc is None


def test_runs_request_once(agent, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ok")
    agent.request("r1")
    agent.tick()
    assert agent.proc is not None and agent.running_id == "r1"
    assert agent.run_until(lambda: agent.proc is None)
    assert agent.status()["state"] == "done" and agent.status()["request_id"] == "r1"
    assert LA.load_agent()["done_id"] == "r1"
    agent.tick()
    assert agent.proc is None                       # không train lại yêu cầu đã xong


def test_crash_out_of_memory_reports_failed(agent, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "crash")
    agent.request("r2")
    assert agent.run_until(lambda: LA.load_agent().get("done_id") == "r2")
    st = agent.status()
    assert st["state"] == "failed" and "MemoryError" in st["reason"] and "thiếu RAM" in st["reason"]
    assert st["finished_at"]


def test_cancel_running_kills_training(agent, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "sleep")
    agent.request("r3")
    assert agent.run_until(lambda: agent.proc is not None and
                           (agent.inst / "tray_models" / "train_status.json").is_file()
                           and agent.status().get("request_id") == "r3")
    proc = agent.proc
    agent.request("r4", cancel_id="r4", cancel_running="r3")        # yêu cầu xếp hàng + huỷ cả lượt đang chạy
    assert agent.run_until(lambda: agent.proc is None and LA.load_agent().get("done_id") == "r4")
    assert proc.poll() is not None
    st = agent.status()
    assert st["state"] == "cancelled" and st["request_id"] == "r3"


def test_cancelled_before_start_is_skipped(agent, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ok")
    agent.request("r5", cancel_id="r5")
    agent.tick()
    assert agent.proc is None and LA.load_agent()["done_id"] == "r5"


def test_final_status_resent_when_pi_was_offline(agent, monkeypatch):
    calls = {"fail": True}
    real = agent.pi.write_json

    def flaky(rel, data, **kw):
        if calls["fail"] and rel.endswith("train_status.json"):
            raise LA.RemoteError("mất mạng")
        return real(rel, data, **kw)

    monkeypatch.setattr(agent.pi, "write_json", flaky)
    agent.running_id = "r6"
    agent.write_status(state="cancelled", reason="thử")
    assert agent.final is not None
    calls["fail"] = False
    agent.tick()
    assert agent.final is None and agent.status()["state"] == "cancelled"


def test_waits_for_charger_before_training(agent, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ok")
    monkeypatch.setattr(LA, "on_battery", lambda: True)
    agent.request("r9")
    agent.tick()
    assert agent.proc is None                       # đang chạy pin: chưa train
    hb = json.loads((agent.inst / "tray_models" / "laptop_agent.json").read_text(encoding="utf-8"))
    assert "cắm sạc" in hb["note"] and hb["busy"] is False
    monkeypatch.setattr(LA, "on_battery", lambda: False)
    agent.tick()
    assert agent.proc is not None and agent.running_id == "r9"
    assert agent.run_until(lambda: agent.proc is None)
    hb = json.loads((agent.inst / "tray_models" / "laptop_agent.json").read_text(encoding="utf-8"))
    assert not hb["note"]
