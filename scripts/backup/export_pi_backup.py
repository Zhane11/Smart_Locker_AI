#!/usr/bin/env python3
"""Create a project-data snapshot on the Pi for the laptop backup job.

The archive contains the application database and the Flask instance/ files the
database points to (face, tray and registered-item photos), but never .env,
database credentials or AI model files (see MODEL_SUFFIXES).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INSTANCE_DIR = PROJECT_ROOT / "instance"


# Heartbeat written by the laptop train agent every 15 s: not data, and it would make
# every run look "changed".
SKIP_NAMES = {"instance/tray_models/laptop_agent.json"}


# AI model files never go into the backup, wherever they sit under instance/: the laptop
# trains them and already has a copy (each tray model ~19 MB). The backup is the database
# plus the photos it points to; JSON files next to the models (current.json, ...) stay.
MODEL_SUFFIXES = (".onnx", ".pt", ".pth", ".tflite", ".engine", ".safetensors")


def skip_models(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if info.isfile() and info.name.lower().endswith(MODEL_SUFFIXES):
        return None
    if info.name in SKIP_NAMES:
        return None
    return info


def fingerprint(sql_path: Path) -> str:
    """sha256 of the dump plus (path, size, mtime) of every instance/ file that goes into
    the archive. Equal fingerprint = nothing to download or import."""
    h = hashlib.sha256()
    with sql_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if INSTANCE_DIR.is_dir():
        for path in sorted(INSTANCE_DIR.rglob("*")):
            if not path.is_file():
                continue
            name = "instance/" + path.relative_to(INSTANCE_DIR).as_posix()
            info = tarfile.TarInfo(name)
            info.type = tarfile.REGTYPE
            if skip_models(info) is None:
                continue
            st = path.stat()
            h.update(f"{name}|{st.st_size}|{st.st_mtime_ns};".encode())
    return h.hexdigest()[:32]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Temporary archive path under /tmp")
    parser.add_argument("--skip-if", default="", help="Fingerprint of the last imported backup: "
                        "if nothing changed since, print UNCHANGED and create no archive")
    args = parser.parse_args()

    output = Path(args.output)
    if output.parent != Path("/tmp") or not output.name.startswith("smart_locker_pi_backup_") or not output.name.endswith(".tar.gz"):
        raise SystemExit("Refusing output path outside the dedicated /tmp backup filename pattern")

    config = dotenv_values(PROJECT_ROOT / ".env")
    required = ("DB_NAME", "DB_USER", "DB_PASSWORD")
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise SystemExit("Missing required database settings in the Pi .env: " + ", ".join(missing))

    dump_bin = shutil.which("mariadb-dump") or shutil.which("mysqldump")
    if not dump_bin:
        raise SystemExit("Neither mariadb-dump nor mysqldump is installed on the Pi")

    db_name = str(config["DB_NAME"])
    db_user = str(config["DB_USER"])
    db_host = str(config.get("DB_HOST") or "127.0.0.1")
    db_port = str(config.get("DB_PORT") or "3306")
    env = os.environ.copy()
    env["MYSQL_PWD"] = str(config["DB_PASSWORD"])

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="smart_locker_backup_") as temp_name:
        temp_dir = Path(temp_name)
        sql_path = temp_dir / "smart_locker.sql"
        archive_tmp = temp_dir / output.name
        command = [
            dump_bin,
            "--host", db_host,
            "--port", db_port,
            "--user", db_user,
            "--default-character-set=utf8mb4",
            "--single-transaction",
            "--routines",
            "--events",
            "--triggers",
            "--hex-blob",
            "--skip-dump-date",          # same data -> same dump -> same fingerprint
            db_name,
        ]
        with sql_path.open("wb") as sql_file:
            result = subprocess.run(command, env=env, stdout=sql_file, check=False)
        if result.returncode != 0:
            raise SystemExit(f"Database export failed with exit code {result.returncode}")

        fp = fingerprint(sql_path)
        if args.skip_if and args.skip_if == fp:
            print(f"UNCHANGED {fp}")
            return 0

        manifest = {
            "format": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_host": socket.gethostname(),
            "database": db_name,
            "fingerprint": fp,
            "included": ["database/smart_locker.sql", "instance/"],
        }
        manifest_path = temp_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        with tarfile.open(archive_tmp, mode="w:gz") as archive:
            archive.add(sql_path, arcname="database/smart_locker.sql")
            archive.add(manifest_path, arcname="manifest.json")
            if INSTANCE_DIR.is_dir():
                archive.add(INSTANCE_DIR, arcname="instance", recursive=True, filter=skip_models)

        os.chmod(archive_tmp, 0o600)
        os.replace(archive_tmp, output)

    print(f"Created project data archive: {output} ({output.stat().st_size} bytes)")
    print(f"FINGERPRINT {fp}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
