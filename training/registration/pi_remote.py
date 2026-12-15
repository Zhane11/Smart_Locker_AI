"""Nói chuyện với app của tủ: Pi qua ssh (bình thường) hoặc một thư mục instance trên máy này (thử).

Dùng chung cho train_registered.py và laptop_agent.py. Mỗi file trong instance/tray_models/ chỉ có
một bên ghi: app ghi train_request.json; laptop ghi train_status.json, laptop_agent.json, current.json
và thư mục model.

Wi-Fi của Pi chập chờn (scp từng đứt giữa chừng), nên mọi lệnh có hạn giờ và thử lại, và trạng thái
train được ghi ở luồng nền (StatusWriter): mất mạng thì việc train vẫn chạy, có mạng lại thì gửi tiếp.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
from datetime import datetime
from pathlib import Path

SSH = shutil.which("ssh") or "D:/Git/usr/bin/ssh.exe"
SCP = shutil.which("scp") or "D:/Git/usr/bin/scp.exe"
SSH_OPTS = ["-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
            "-o", "BatchMode=yes"]
# Windows: không bật cửa sổ console cho ssh khi chạy ẩn
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class RemoteError(RuntimeError):
    """Không nói chuyện được với Pi (mất mạng, Pi tắt...)."""


class SshPi:
    def __init__(self, host="pi", repo="~/Smart_Locker_AI", log=_log):
        self.host, self.repo, self.log = host, repo, log
        self.label = f"{host}:{repo}"

    # -- thấp -------------------------------------------------------------------------------- #
    def run(self, cmd, stdin=None, timeout=60, tries=4, quiet=False):
        last = None
        for i in range(tries):
            try:
                r = subprocess.run([SSH, *SSH_OPTS, self.host, cmd], input=stdin, capture_output=True,
                                   timeout=timeout, creationflags=_NO_WINDOW)
                if r.returncode == 0:
                    return r.stdout
                last = r.stderr.decode("utf-8", "replace").strip()
            except subprocess.TimeoutExpired:
                last = "hết giờ"
            if not quiet:
                self.log(f"ssh lỗi ({last[:120]}), thử lại {i + 1}/{tries}")
            if i + 1 < tries:
                time.sleep(5 * (i + 1))
        raise RemoteError(f"ssh không chạy được: {cmd[:80]} ({last})")

    def _path(self, rel):
        return f"{self.repo}/instance/{rel}"

    # -- JSON ------------------------------------------------------------------------------- #
    def read_json(self, rel, tries=2, timeout=30, quiet=False):
        out = self.run(f"cat {self._path(rel)} 2>/dev/null || echo null", timeout=timeout, tries=tries,
                       quiet=quiet)
        try:
            return json.loads(out.decode("utf-8") or "null")
        except ValueError:
            return None

    def write_json(self, rel, data, tries=4, timeout=60, quiet=False):
        """Ghi nguyên tử (file tạm rồi os.replace) để app không đọc phải file dở."""
        py = ("import json,os,sys;p=os.path.expanduser(sys.argv[1]);os.makedirs(os.path.dirname(p),exist_ok=True);"
              "d=sys.stdin.read();json.loads(d);open(p+'.tmp','w',encoding='utf-8').write(d);os.replace(p+'.tmp',p)")
        self.run(f"python3 -c \"{py}\" {self._path(rel)}", tries=tries, timeout=timeout, quiet=quiet,
                 stdin=json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"))

    # -- dữ liệu ----------------------------------------------------------------------------- #
    def pull_registered(self, dst):
        """Kéo registered_items (bỏ enroll.npz) về dst. Trả thư mục registered_items."""
        dst = Path(dst)
        dst.mkdir(parents=True, exist_ok=True)
        tgz = dst / "registered_items.tgz"
        err = ""
        for i in range(4):
            try:
                with open(tgz, "wb") as f:
                    r = subprocess.run([SSH, *SSH_OPTS, self.host,
                                        f"cd {self.repo}/instance && tar czf - --exclude=enroll.npz registered_items"],
                                       stdout=f, stderr=subprocess.PIPE, timeout=600, creationflags=_NO_WINDOW)
                if r.returncode == 0:
                    with tarfile.open(tgz) as t:
                        t.extractall(dst, filter="data")
                    return dst / "registered_items"
                err = r.stderr.decode("utf-8", "replace")
            except (subprocess.TimeoutExpired, tarfile.TarError, EOFError) as exc:
                err = str(exc)
            self.log(f"kéo ảnh đăng ký lỗi ({err.strip()[:120]}), thử lại {i + 1}/4")
            time.sleep(10 * (i + 1))
        raise RemoteError("không kéo được ảnh đăng ký từ Pi")

    def put_model(self, local, rel):
        """Gửi file model, kiểm sha256 trên Pi; lệch thì gửi lại. Trả sha256."""
        sha = hashlib.sha256(Path(local).read_bytes()).hexdigest()
        remote = self._path(rel)
        self.run(f"mkdir -p {os.path.dirname(remote)}")
        for _ in range(3):
            for i in range(4):
                try:
                    r = subprocess.run([SCP, *SSH_OPTS, str(local), f"{self.host}:{remote}"],
                                       capture_output=True, timeout=300, creationflags=_NO_WINDOW)
                    if r.returncode == 0:
                        break
                    err = r.stderr.decode("utf-8", "replace")
                except subprocess.TimeoutExpired:
                    err = "hết giờ"
                self.log(f"scp lỗi ({err.strip()[:120]}), thử lại {i + 1}/4")
                time.sleep(5 * (i + 1))
            else:
                raise RemoteError(f"không gửi được {local}")
            got = self.run(f"sha256sum {remote}").decode().split()[0]
            if got == sha:
                return sha
            self.log(f"sha256 trên Pi lệch ({got[:12]} != {sha[:12]}), gửi lại")
        raise RemoteError("model trên Pi không khớp sha256 sau 3 lần gửi")

    def disable_manifest(self):
        self.run(f"cd {self.repo}/instance/tray_models 2>/dev/null && [ -f current.json ] && "
                 "mv current.json current.json.off || true")

    def prune(self, keep):
        self.run(f"cd {self.repo}/instance/tray_models && ls -1d g*/ 2>/dev/null | sort | head -n -{keep} "
                 "| xargs -r rm -rf")


class LocalPi:
    """Một thư mục instance trên chính máy này (thử trên PC, hoặc app chạy trên laptop)."""

    def __init__(self, instance_dir, log=_log):
        self.root = Path(instance_dir)
        self.log = log
        self.label = str(self.root)

    def read_json(self, rel, **_):
        try:
            return json.loads((self.root / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def write_json(self, rel, data, **_):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def pull_registered(self, dst):
        dst = Path(dst) / "registered_items"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.root / "registered_items", dst, ignore=shutil.ignore_patterns("enroll.npz"))
        return dst

    def put_model(self, local, rel):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, p)
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def disable_manifest(self):
        p = self.root / "tray_models" / "current.json"
        if p.is_file():
            os.replace(p, p.with_name("current.json.off"))

    def prune(self, keep):
        gens = sorted(d for d in (self.root / "tray_models").glob("g*") if d.is_dir())
        for d in gens[:-keep] if keep else gens:
            shutil.rmtree(d, ignore_errors=True)


def make_remote(instance=None, host="pi", log=_log):
    return LocalPi(instance, log=log) if instance else SshPi(host=host, log=log)


class StatusWriter:
    """Ghi train_status.json ở luồng nền: lần gọi update() không bao giờ chờ mạng.

    Luôn gửi bản mới nhất; gửi hỏng thì thử lại sau; cứ HEARTBEAT giây gửi lại một lần dù không có gì
    đổi (để trang web biết laptop còn sống trong các bước dài). Bản sao cục bộ ở local_copy (chương
    trình trực đọc để ghi trạng thái cuối nếu tiến trình train chết đột ngột)."""

    HEARTBEAT = 30
    REL = "tray_models/train_status.json"

    def __init__(self, remote, data, local_copy=None, enabled=True, log=_log):
        self.remote, self.data, self.local_copy, self.enabled, self.log = remote, dict(data), local_copy, enabled, log
        self._dirty = threading.Event()
        self._written = threading.Event()
        self._stop = False
        self._lock = threading.Lock()
        self._failing = False
        if enabled:
            threading.Thread(target=self._loop, name="status-writer", daemon=True).start()

    def update(self, **kw):
        with self._lock:
            self.data.update(kw, heartbeat=now())
            snap = dict(self.data)
            self._written.clear()
        if self.local_copy:
            try:
                Path(self.local_copy).write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError:
                pass
        if not self.enabled:
            self.log("trạng thái:", {k: v for k, v in snap.items() if k not in ("per_item",)})
            return
        self._dirty.set()

    def flush(self, timeout=180):
        """Chờ bản mới nhất tới được Pi (dùng cho trạng thái cuối). True nếu đã gửi."""
        if not self.enabled:
            return True
        self._dirty.set()
        return self._written.wait(timeout)

    def _loop(self):
        while not self._stop:
            self._dirty.wait(self.HEARTBEAT if not self._failing else 15)
            self._dirty.clear()
            with self._lock:
                self.data["heartbeat"] = now()
                snap = dict(self.data)
            try:
                self.remote.write_json(self.REL, snap, tries=1, timeout=30, quiet=True)
                if self._failing:
                    self.log("đã gửi lại được trạng thái lên Pi")
                self._failing = False
                with self._lock:
                    if self.data.get("heartbeat") == snap["heartbeat"]:
                        self._written.set()
            except Exception as exc:
                if not self._failing:
                    self.log("không ghi được trạng thái lên Pi (train vẫn chạy, sẽ thử lại):", exc)
                self._failing = True
