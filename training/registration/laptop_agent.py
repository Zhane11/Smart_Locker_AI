"""Chương trình trực trên laptop: chờ admin bấm "Gửi laptop train" trên web của tủ rồi tự train.

    cd training/registration
    ..\\objects\\venv_train\\Scripts\\python.exe laptop_agent.py                # trực, nói chuyện với Pi qua ssh
    ..\\objects\\venv_train\\Scripts\\python.exe laptop_agent.py --instance D:/.../instance   # thử trên PC

Cài để tự chạy mỗi lần đăng nhập Windows (chạy ẩn): powershell -File install_train_agent.ps1

Mỗi 15 giây (10 giây khi đang train):
  - ghi nhịp tim instance/tray_models/laptop_agent.json lên Pi (trang web hiện "Laptop trực tuyến");
  - đọc instance/tray_models/train_request.json. Có yêu cầu mới thì chạy train_registered.py (một lần
    train cho MỌI vật đang dùng). Có yêu cầu mới tới giữa lúc đang train thì train lại ngay sau lượt đó.
  - yêu cầu bị huỷ trên web thì dừng tiến trình train (cả cây tiến trình) và ghi trạng thái "đã huỷ".
Mất mạng tới Pi: việc train vẫn chạy trên laptop; trang web báo "mất liên lạc" sau 3 phút và tự hết khi
có mạng lại. Model đã đạt mà chưa gửi được thì cứ 60 giây gửi lại (train_registered.py --push-pending).
Tiến trình train chết đột ngột (hết RAM...) thì ghi "không đạt" kèm dòng lỗi cuối; một yêu cầu chết
2 lần thì thôi, chờ admin bấm lại. Laptop khởi động lại giữa chừng thì yêu cầu được train lại từ đầu.
Trong lúc train, Windows không tự ngủ (SetThreadExecutionState).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pi_remote import RemoteError, make_remote, now  # noqa: E402

STATE = Path(os.environ.get("REG_TRAIN_STATE") or HERE / "state")   # đổi được khi thử
AGENT_FILE = STATE / "agent.json"
LOG_FILE = STATE / "agent.log"
LAST_STATUS = STATE / "last_status.json"
PENDING = STATE / "pending_push.json"
TRAIN = HERE / "train_registered.py"
EXIT_PENDING_PUSH = 3
MAX_CRASHES = 2
VERSION = 1


def log(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass          # pythonw: không có console
    try:
        STATE.mkdir(exist_ok=True)
        if LOG_FILE.is_file() and LOG_FILE.stat().st_size > 1_000_000:
            os.replace(LOG_FILE, LOG_FILE.with_suffix(".log.1"))
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def load_agent():
    try:
        return json.loads(AGENT_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"done_id": None, "crashes": {}}


def save_agent(d):
    STATE.mkdir(exist_ok=True)
    tmp = AGENT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, AGENT_FILE)


def gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                           timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.decode("utf-8", "replace").strip().splitlines()[0] if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return None


def keep_awake(on):
    """Không cho Windows ngủ khi đang train (màn hình vẫn được tắt)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


def on_battery():
    """True khi laptop đang chạy pin (không cắm sạc)."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        class _PS(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                        ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
        ps = _PS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(ps)):
            return ps.ac == 0
    except Exception:
        pass
    return False


def lower_own_priority():
    """Chương trình trực chỉ ngồi chờ: để ưu tiên thấp nhất, không giành CPU của người dùng."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p       # HANDLE 64 bit, mặc định ctypes cắt thành int
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)      # IDLE_PRIORITY_CLASS
    except Exception:
        pass


def single_instance():
    """Chỉ một chương trình trực mỗi máy (khoá file, tự nhả khi tiến trình chết)."""
    STATE.mkdir(exist_ok=True)
    f = open(STATE / "agent.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None
    return f


def kill_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        proc.kill()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        pass


def tail(path, n=40):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [ln for ln in lines[-n:] if ln.strip()]


def last_error(path):
    """Dòng lỗi có ích nhất ở cuối log (MemoryError, CUDA out of memory, ...)."""
    lines = tail(path, 80)
    for ln in reversed(lines):
        if any(k in ln for k in ("Error", "error", "Exception", "lỗi")) and not ln.startswith(" "):
            return ln.strip()[:300]
    return lines[-1].strip()[:300] if lines else "không rõ"


class Agent:
    def __init__(self, args):
        self.args = args
        self.pi = make_remote(args.instance, host=args.host, log=log)
        self.state = load_agent()
        self.proc = None
        self.running_id = None
        self.run_log = None
        self.pi_ok = None
        self.final = None
        self.next_pending_try = 0
        self.host = socket.gethostname()
        self.gpu = gpu_name()
        self.note = None

    # -------------------------------------------------------------------------------------------- #
    def heartbeat(self, note=None):
        data = {"host": self.host, "last_seen": now(), "busy": self.proc is not None,
                "request_id": self.running_id, "gpu": self.gpu, "version": VERSION,
                "pending_push": PENDING.is_file(), "note": note or self.note}
        try:
            self.pi.write_json("tray_models/laptop_agent.json", data, tries=1, timeout=30, quiet=True)
            req = self.pi.read_json("tray_models/train_request.json", tries=1, timeout=30, quiet=True)
        except RemoteError as exc:
            if self.pi_ok is not False:
                log("mất kết nối tới Pi (", self.pi.label, "):", str(exc)[:160])
            self.pi_ok = False
            return None, False
        if self.pi_ok is False:
            log("đã kết nối lại Pi")
        self.pi_ok = True
        return req, True

    def write_status(self, **kw):
        """Ghi trạng thái cuối khi tiến trình train không tự ghi được (bị huỷ, chết đột ngột)."""
        try:
            st = json.loads(LAST_STATUS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st = {}
        if st.get("request_id") != self.running_id:
            st = {"generation": "c" + datetime.now().strftime("%Y%m%d_%H%M%S"), "started_at": now(),
                  "request_id": self.running_id, "items": [], "per_item": {}}
        st.update(kw, heartbeat=now(), finished_at=now())
        st["progress"] = dict(st.get("progress") or {}, eta_s=None)
        self.queue_final(st)

    def queue_final(self, st):
        """Trạng thái cuối phải tới được Pi: gửi ngay, hỏng thì mỗi vòng gửi lại tới khi được."""
        self.final = st
        self.send_final()

    def send_final(self):
        if not self.final:
            return
        try:
            self.pi.write_json("tray_models/train_status.json", self.final, tries=1, timeout=30, quiet=True)
            log("đã gửi trạng thái cuối lên Pi:", self.final.get("state"))
            self.final = None
        except RemoteError:
            pass

    # -------------------------------------------------------------------------------------------- #
    def start(self, req):
        rid = req["id"]
        STATE.mkdir(exist_ok=True)
        (STATE / "logs").mkdir(exist_ok=True)
        self.run_log = STATE / "logs" / f"{rid}.log"
        cmd = [sys.executable, "-u", str(TRAIN), "--request-id", rid, "--workers", str(self.args.workers),
               "--host", self.args.host]
        if self.args.instance:
            cmd += ["--instance", self.args.instance]
        cmd += self.args.train_args
        log("bắt đầu train cho yêu cầu", rid, "của", req.get("requested_by"), "->", self.run_log.name)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        # ít luồng CPU cho torch/numpy/opencv: train vẫn dùng GPU, máy còn CPU cho việc khác
        n = str(max(1, min(4, (os.cpu_count() or 4) // 3)))
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(k, n)
        out = open(self.run_log, "a", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "IDLE_PRIORITY_CLASS", 0)
        self.proc = subprocess.Popen(cmd, cwd=str(HERE), stdout=out, stderr=subprocess.STDOUT, env=env,
                                     creationflags=flags)
        out.close()
        self.running_id = rid
        self.final = None
        keep_awake(True)

    def finish(self, code):
        rid = self.running_id
        if code == 0:
            log("yêu cầu", rid, "xong (mã 0)")
            try:
                st = json.loads(LAST_STATUS.read_text(encoding="utf-8"))
                if st.get("request_id") == rid and st.get("state") in ("done", "failed"):
                    self.queue_final(st)     # tiến trình train có thể đã thoát khi Pi đang mất mạng
            except (OSError, ValueError):
                pass
        elif code == EXIT_PENDING_PUSH:
            log("yêu cầu", rid, "đạt nhưng chưa gửi được model, sẽ gửi lại khi Pi có mạng")
            self.next_pending_try = time.time() + 60
        else:
            crashes = self.state.setdefault("crashes", {})
            crashes[rid] = crashes.get(rid, 0) + 1
            err = last_error(self.run_log)
            log(f"tiến trình train chết (mã {code}, lần {crashes[rid]}): {err}")
            hint = ""
            if "MemoryError" in err or "OutOfMemory" in err or "out of memory" in err.lower():
                hint = " Laptop thiếu RAM/VRAM: đóng bớt chương trình rồi bấm Gửi laptop train lại."
            self.write_status(state="failed", step="lỗi", reason=f"Tiến trình train trên laptop bị dừng: {err}.{hint}")
            if crashes[rid] < MAX_CRASHES and not hint:
                log("sẽ thử lại yêu cầu", rid)
                self.proc, self.running_id = None, None
                keep_awake(False)
                save_agent(self.state)
                return
        self.state["done_id"] = rid
        save_agent(self.state)
        self.proc, self.running_id = None, None
        keep_awake(False)

    def cancel(self):
        log("huỷ yêu cầu", self.running_id, "theo lệnh trên web")
        kill_tree(self.proc)
        self.write_status(state="cancelled", step="đã huỷ", reason="Admin đã huỷ trên web. Pi giữ model đang dùng.")
        self.state["done_id"] = self.running_id
        save_agent(self.state)
        self.proc, self.running_id = None, None
        keep_awake(False)

    def try_pending_push(self):
        if not PENDING.is_file() or self.proc is not None or time.time() < self.next_pending_try:
            return
        self.next_pending_try = time.time() + 60
        r = subprocess.run([sys.executable, "-u", str(TRAIN), "--push-pending", "--host", self.args.host]
                           + (["--instance", self.args.instance] if self.args.instance else []),
                           cwd=str(HERE), capture_output=True, env=dict(os.environ, PYTHONUTF8="1"),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log("gửi lại model chờ:", "xong" if r.returncode == 0 else f"chưa được (mã {r.returncode})")

    # -------------------------------------------------------------------------------------------- #
    def tick(self):
        if self.proc is not None and self.proc.poll() is not None:
            self.finish(self.proc.returncode)
        req, ok = self.heartbeat()
        if not ok:
            return
        self.send_final()
        req = req or {}
        rid = req.get("id")
        cancelled = bool(rid) and req.get("cancel_id") == rid
        if self.proc is not None:
            if (cancelled and rid == self.running_id) or req.get("cancel_running") == self.running_id:
                self.cancel()
            return
        if PENDING.is_file():
            self.try_pending_push()
        if not rid or rid == self.state.get("done_id"):
            return
        if cancelled:
            log("yêu cầu", rid, "đã bị huỷ trước khi bắt đầu")
            self.state["done_id"] = rid
            save_agent(self.state)
            return
        if on_battery() and not self.args.allow_battery:
            if self.note is None:
                log("có yêu cầu", rid, "nhưng laptop đang chạy pin, chờ cắm sạc mới train")
            self.note = "Laptop đang chạy pin, sẽ train khi cắm sạc."
            self.heartbeat()
            return
        self.note = None
        self.start(req)
        self.heartbeat()

    def run(self):
        log(f"chương trình trực chạy trên {self.host} (GPU: {self.gpu or 'không thấy'}), nói chuyện với {self.pi.label}")
        try:
            while True:
                try:
                    self.tick()
                except Exception as exc:          # không để một lỗi lạ làm chết chương trình trực
                    log("lỗi:", repr(exc)[:300])
                time.sleep(self.args.poll_busy if self.proc is not None else self.args.poll)
        finally:
            if self.proc is not None:
                log("chương trình trực thoát, dừng train đang chạy")
                kill_tree(self.proc)
            keep_awake(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", help="thư mục instance trên máy này thay cho Pi (thử)")
    ap.add_argument("--host", default="pi")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--poll", type=float, default=15)
    ap.add_argument("--poll-busy", type=float, default=10)
    ap.add_argument("--allow-battery", action="store_true", help="train cả khi laptop đang chạy pin")
    ap.add_argument("train_args", nargs=argparse.REMAINDER,
                    help="sau dấu -- : tham số thêm cho train_registered.py (vd. -- --epochs 2)")
    args = ap.parse_args()
    if args.train_args and args.train_args[0] == "--":
        args.train_args = args.train_args[1:]
    lock = single_instance()
    if lock is None:
        log("đã có một chương trình trực khác đang chạy trên máy này, thoát")
        return 1
    lower_own_priority()
    Agent(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
