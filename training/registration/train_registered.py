"""Train chính thức vật đã đăng ký (chạy trên laptop), rồi gửi model lên Pi nếu qua kiểm tra.

    cd training/registration
    ..\\objects\\venv_train\\Scripts\\python.exe train_registered.py            # kéo từ Pi, train, gửi
    ..\\objects\\venv_train\\Scripts\\python.exe train_registered.py --no-push  # train, chấm, không gửi
    ..\\objects\\venv_train\\Scripts\\python.exe train_registered.py --local <thư mục registered_items>
    ..\\objects\\venv_train\\Scripts\\python.exe train_registered.py --push-pending   # gửi lại model đã đạt

Bình thường KHÔNG chạy tay: laptop_agent.py chạy script này khi admin bấm "Gửi laptop train" trên web.

Các bước:
  1. Kéo instance/registered_items từ Pi (tar qua ssh, thử lại 4 lần, kiểm giải nén được).
  2. Gán ô lớp cho từng vật đang dùng (giữ ô cũ, vật xoá trả ô). Hết ô thì nới đầu phân loại thêm 10 ô,
     chép trọng số cũ sang (5 món mẫu và vật đã học không phải học lại).
  3. Ghép ảnh kiểu SYN3 (synth_copy_paste.py) từ ảnh đăng ký: vật mới nằm riêng, nằm sát, bị che, nằm
     cùng món mẫu và vật lạ. Mỗi vật giữ 2 ảnh đăng ký không cho train để làm bài kiểm tra riêng.
  4. Fine-tune từ model đang dùng (lần đầu: obb_800_B_slots) 12 epoch, đóng băng phần trích đặc trưng
     (11 lớp đầu), trộn 40% ảnh train của obb_800_B để không quên 5 món mẫu. Ảnh ghép lưu sẵn theo từng
     vật ở state/cache/, lượt sau chỉ ghép cho vật mới. (Từ 9/12; trước đó train hết, 20 epoch, 100% ảnh
     cũ: 1 vật 19 phút; cách mới 1 vật 9 phút, S04 91/94.)
  5. Kiểm tra (phải qua CẢ HAI): S04 ≥ 88/94 ở một conf trong 0,3-0,6 (mức sàn cố định, không so với
     model đang chạy; model gốc 90/94, từ 9/12 chấp nhận kém hơn 2 ảnh vì S04 dao động 1-2 ảnh) và ít ảnh S04 bị báo nhầm vật mới; mỗi vật mới đếm đúng ≥ 80% ảnh ghép kiểm tra.
     S04 lên xuống 1-2 ảnh giữa các epoch nên chấm các mốc lưu mỗi 2 epoch ở nửa sau và giữ mốc tốt nhất
     (state/runs/<thế hệ>_a<lần>/weights/chosen.pt).
     Không qua thì thử lại một lần với công thức nặng hơn (gấp đôi ảnh ghép, 1,6 lần số epoch).
  6. Qua thì export ONNX, gửi lên Pi (thử lại, kiểm sha256 trên Pi), rồi mới ghi current.json (thay
     model ngay, app tự nạp lại). Giữ 3 thế hệ gần nhất để quay về. Không qua: Pi giữ model cũ, vật vẫn
     được nhận tạm, trang admin hiện lý do.
Trạng thái từng bước (kèm phần trăm, epoch) ghi vào instance/tray_models/train_status.json trên Pi
(trang admin đọc) ở luồng nền, mất mạng không làm dừng train. Gửi model hỏng vì mất mạng thì model đã
đạt được giữ ở state/pending_push.json và chương trình trực gửi lại khi Pi có mạng (mã thoát 3).
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OBJ = HERE.parent / "objects"
sys.path.insert(0, str(OBJ))
import synth_copy_paste as SY  # noqa: E402
from classes import CLASSES as BASE  # noqa: E402

STATE = Path(os.environ.get("REG_TRAIN_STATE") or HERE / "state")   # đổi được khi thử
BASE_MODEL = OBJ / "runs" / "obb" / "obb_800_B_slots" / "weights" / "best.pt"
YOLO_B = OBJ / "dataset" / "yolo_B"
S04 = OBJ / "dataset" / "raw" / "S04"
PI = "pi"
SLOT_STEP = 10
S04_FLOOR = 88          # model gốc obb_800_B_slots 90/94; trước 9/12 là 90
S04_NEW_FP_MAX = 2
ITEM_FLOOR = 0.80
CONFS = (0.5, 0.4, 0.6, 0.3)   # thứ tự ưu tiên khi bằng điểm
HOLDOUT = 2
KEEP_GENERATIONS = 3
COMPOSE_VERSION = 1            # đổi cách ghép ảnh thì tăng số này để bỏ ảnh ghép lưu sẵn
SAVE_EVERY = 2                 # lưu mốc mỗi 2 epoch, chấm S04 từ nửa sau lượt train để chọn mốc tốt nhất


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------- #
# Trạng thái và tiến trình (trang web vẽ thanh phần trăm từ đây)

from pi_remote import RemoteError, StatusWriter, make_remote  # noqa: E402

# phần trăm của từng bước trong một lượt train
P_PULL, P_COMPOSE, P_TRAIN, P_CHECK, P_PUSH = 0, 4, 15, 86, 94
PENDING = STATE / "pending_push.json"
EXIT_PENDING_PUSH = 3


def set_status(args, **kw):
    args.sw.update(**kw)


def progress(args, percent, step=None, force=False, **extra):
    """Cập nhật thanh tiến trình; tối đa mỗi 10 s một lần trừ khi force (bước mới)."""
    t = time.time()
    if not force and t - getattr(args, "_last_prog", 0) < 10:
        return
    args._last_prog = t
    prog = dict(args.sw.data.get("progress") or {}, percent=int(max(0, min(100, percent))), **extra)
    kw = {"progress": prog}
    if step:
        kw["step"] = step
    set_status(args, **kw)


# ---------------------------------------------------------------------------------------------- #
# Ô lớp

def load_state():
    p = STATE / "slots.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"n_slots": SLOT_STEP, "slots": {}, "model": str(BASE_MODEL), "generation": None}


def assign_slots(st, active):
    slots = {k: v for k, v in st["slots"].items() if k in active}
    used = set(slots.values())
    for k in sorted(active):
        if k in slots:
            continue
        free = next((i for i in range(st["n_slots"]) if i not in used), None)
        if free is None:
            st["n_slots"] += SLOT_STEP
            free = next(i for i in range(st["n_slots"]) if i not in used)
        slots[k] = free
        used.add(free)
    return slots


def names_for(n_slots, slots):
    names = list(BASE) + [f"slot_{i}" for i in range(n_slots)]
    for k, i in slots.items():
        names[len(BASE) + i] = k
    return names


def expand_head(pt_in, nc_new, pt_out):
    """Nới số lớp của model OBB, chép trọng số cũ (các hàng lớp đầu giữ nguyên)."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import OBBModel
    old = YOLO(str(pt_in)).model
    cfg = dict(old.yaml)
    cfg["nc"] = nc_new
    new = OBBModel(cfg, nc=nc_new, verbose=False)
    sd_old, sd_new = old.state_dict(), new.state_dict()
    copied = partial = 0
    for k, v in sd_new.items():
        o = sd_old.get(k)
        if o is None:
            continue
        if o.shape == v.shape:
            sd_new[k] = o.clone()
            copied += 1
        elif o.dim() == v.dim() and o.shape[1:] == v.shape[1:] and o.shape[0] < v.shape[0]:
            # hàng lớp mới: trọng số 0, bias = bias thấp nhất của lớp cũ -> lớp mới im lặng cho tới khi train
            t = v.clone()
            t[:o.shape[0]] = o
            if o.dim() == 1:
                t[o.shape[0]:] = o.min()
            else:
                t[o.shape[0]:] = 0
            sd_new[k] = t
            partial += 1
    new.load_state_dict(sd_new)
    new.names = {i: n for i, n in enumerate(list(old.names.values()) + [f"slot_x{i}" for i in range(nc_new - len(old.names))])}
    import torch
    ckpt = torch.load(str(pt_in), map_location="cpu", weights_only=False)
    args = dict(ckpt.get("train_args") or {}, task="obb")
    torch.save({"model": new.half(), "train_args": args, "epoch": -1, "date": now()}, pt_out)
    log(f"nới đầu phân loại lên {nc_new} lớp: chép {copied} tensor, {partial} tensor chép một phần")


# ---------------------------------------------------------------------------------------------- #
# Ghép ảnh

def ring_bg_l(full, mask_full):
    """Độ sáng nền khay quanh vật lúc chụp (vòng 18-40 px ở ảnh 800, như synth_copy_paste)."""
    lab_l = SY.lab_blur(full)[..., 0]
    m = (mask_full > 0).astype(np.uint8)
    outer = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (80 * SY.S + 1,) * 2))
    inner = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (36 * SY.S + 1,) * 2))
    ring = (outer > 0) & (inner == 0)
    return float(np.median(lab_l[ring])) if ring.any() else float(np.median(lab_l))


def make_cutouts(reg_dir, items, slots, lib):
    """Ảnh RGBA cho synth_copy_paste.Cutout từ ảnh đăng ký. Trả {key: (train_metas, holdout_metas)}."""
    out = lib / "cutouts"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for key, it in items.items():
        photos = [p for p in it["photos"] if p.get("ok") and p.get("origin")]
        rng = random.Random(key)
        rng.shuffle(photos)
        metas = []
        for p in photos:
            pdir = reg_dir / key / "photos"
            full = cv2.imread(str(pdir / f"{p['stem']}_full.jpg"))
            crop = cv2.imread(str(pdir / f"{p['stem']}_crop.jpg"))
            mask = cv2.imread(str(pdir / f"{p['stem']}_mask.png"), cv2.IMREAD_GRAYSCALE)
            if full is None or crop is None or mask is None:
                continue
            x0, y0 = p["origin"]
            mfull = np.zeros(full.shape[:2], np.uint8)
            mfull[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
            name = f"new_{key}_{p['stem']}.png"
            # alpha mềm ở viền như cutout của rembg
            alpha = cv2.GaussianBlur(mask, (5, 5), 0)
            cv2.imwrite(str(out / name), np.dstack([crop, alpha]))
            metas.append({"file": name, "kind": "ref", "cls": key, "image": p["stem"], "layout": key,
                          "area": int((mask > 127).sum()), "x0": int(x0), "y0": int(y0),
                          "src_bg_l": round(ring_bg_l(full, mfull), 2)})
        hold = min(HOLDOUT, max(0, len(metas) - 4))
        res[key] = (metas[hold:], metas[:hold])
    return res


def compose(names, base_meta, new_metas, out, n_per_item, seed, prefix, on_progress=None, focus=None):
    """Ảnh ghép có ít nhất một vật mới. new_metas: {key: [meta]}. focus: chỉ ghép ảnh cho các vật này
    (vật khác vẫn có thể xuất hiện cạnh bên)."""
    SY.CLASSES = names                      # Cutout.cls = chỉ số trong danh sách mới
    lib = Path(new_metas["_lib"])
    all_keys = [k for k in new_metas if k != "_lib" and new_metas[k]]
    keys = [k for k in (focus or all_keys) if k in all_keys]
    if not keys:
        return 0
    base_cuts = [SY.Cutout(m, SY.LIB / "cutouts", thin=m["cls"] in ("but_bi", "so_tay"),
                           platform=m["cls"] == "so_tay") for m in base_meta]
    new_cuts = {}
    for k in all_keys:
        cs = []
        for m in new_metas[k]:
            c = SY.Cutout(m, lib / "cutouts")
            long_, short = c.size, max(1.0, float(c.alpha.sum()) / max(c.size, 1.0))
            c.thin = long_ / short >= 3.0        # vật dài mảnh (bút, thước): được gác lên món khác
            cs.append(c)
        new_cuts[k] = cs
    allc = base_cuts + [c for v in new_cuts.values() for c in v]
    pools = {c: [k for k in allc if k.cls == c] for c in range(len(names))}
    pools["foreign"] = [k for k in base_cuts if k.cls is None]
    pools["thin"] = [k for k in allc if k.thin]
    pools["thin_ref"] = [k for k in allc if k.thin and k.cls is not None]
    pools["thin_f"] = [k for k in base_cuts if k.thin and k.cls is None]
    pools["all"] = allc
    refs_base = [k for k in base_cuts if k.cls is not None]
    bgs = [cv2.imread(str(SY.RAW / SY.SRC_SESSION / "full" / b)) for b in SY.BG_IMAGES]
    cand = json.loads((SY.LIB / "candidates.json").read_text(encoding="utf-8"))["images"]
    levels = [im["bg_level"] for im in cand if im["bg_level"]]
    rng = random.Random(seed)
    np.random.seed(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    done = tries = 0
    total = n_per_item * len(keys)
    while done < total and tries < total * 30:
        tries += 1
        key = keys[done % len(keys)]
        new = rng.choice(new_cuts[key])
        d = rng.randint(4, 8) * SY.S
        ang = math.radians(rng.uniform(25, 75))
        sc = SY.Scene(rng.choice(bgs), rng, (d * math.cos(ang), d * math.sin(ang)),
                      rng.choice(levels) * rng.uniform(0.95, 1.05))
        kind = rng.choice(["rieng", "rieng", "sat", "che", "tron", "vatla"])
        if kind == "rieng":
            ok = SY.place_free(sc, new) is not None
            for _ in range(rng.randint(0, 3)):
                SY.place_free(sc, rng.choice(refs_base))
        elif kind == "sat":
            ok = SY.place_free(sc, new) is not None
            if ok:
                pool = new_cuts[key] if rng.random() < 0.3 else refs_base
                ok = SY.place_touch(sc, SY.some(pool, rng)) is not None
        elif kind == "che":
            if new.thin and rng.random() < 0.5:
                ok = SY.place_free(sc, rng.choice([c for c in refs_base if not c.tall])) is not None
                ok = ok and SY.place_over(sc, 0, [new]) is not None
            else:
                ok = SY.place_free(sc, new) is not None
                ok = ok and SY.place_over(sc, 0, SY.some(pools["thin"], rng)) is not None
        elif kind == "tron":
            for _ in range(rng.randint(1, 3)):
                SY.place_free(sc, rng.choice(refs_base + [c for v in new_cuts.values() for c in v]))
            ok = (SY.place_touch(sc, [new]) if sc.items and rng.random() < 0.5 else SY.place_free(sc, new)) is not None
        else:
            ok = SY.place_free(sc, new) is not None
            if ok and pools["foreign"]:
                SY.place_free(sc, rng.choice(pools["foreign"]))
        if not ok or not any(it["cut"].meta["cls"] == key for it in sc.items):
            continue
        refs = [i for i, it in enumerate(sc.items) if it["cut"].cls is not None]
        if any(sc.visible(i) < SY.MIN_VISIBLE for i in refs):
            continue
        img = sc.finish(rng)
        name = f"{prefix}_{done + 1:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for i in refs:
            pts = np.clip(SY.visible_box(sc, i) / [SY.W, SY.H], 0, 1)
            lines.append(f"{sc.items[i]['cut'].cls} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
        done += 1
        if on_progress:
            on_progress(done, total)
    log(f"ghép {done} ảnh -> {out}")
    return done


def item_sig(reg_dir, key, item, exclude):
    """Dấu của bộ ảnh đăng ký một vật + thư viện ảnh cắt: đổi thì ảnh ghép lưu sẵn của vật đó bỏ đi."""
    h = hashlib.sha1(f"v{COMPOSE_VERSION}".encode())
    for ph in sorted(item["photos"], key=lambda x: x["stem"]):
        if ph.get("ok") and ph.get("origin"):
            f = reg_dir / key / "photos" / f"{ph['stem']}_crop.jpg"
            h.update(f"{ph['stem']}:{ph['origin']}:{f.stat().st_size if f.exists() else 0};".encode())
    h.update(json.dumps(sorted(exclude)).encode())
    return h.hexdigest()[:12]


def cached_compose(names, base_meta, new_metas, out, n_per_item, seed, prefix, sigs, on_progress=None):
    """Như compose nhưng lưu ảnh ghép theo từng vật ở state/cache/<loại>/<vật>/<dấu>/ (nhãn ghi theo tên lớp)
    và dùng lại ở lượt sau: chỉ vật mới (hoặc vật có ảnh nằm cạnh một vật đã xoá) phải ghép lại."""
    keys = [k for k in new_metas if k != "_lib" and new_metas[k]]
    active = set(keys)
    kind_dir = STATE / "cache" / f"{prefix}{n_per_item}_s{seed}"
    if kind_dir.is_dir():                              # vật đã xoá: bỏ ảnh lưu sẵn
        for d in kind_dir.iterdir():
            if d.is_dir() and d.name not in active:
                shutil.rmtree(d, ignore_errors=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    total, done, reused = n_per_item * len(keys), 0, []
    for key in keys:
        cdir = kind_dir / key / sigs[key]
        meta = {}
        if (cdir / "meta.json").is_file():
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        usable = [st for st, ks in meta.items() if set(ks) <= active]
        if len(usable) >= 0.9 * n_per_item:
            reused.append(key)
        else:
            if (kind_dir / key).exists():
                shutil.rmtree(kind_dir / key, ignore_errors=True)
            tmp = kind_dir / key / (sigs[key] + ".tmp")
            base_done = done
            compose(names, base_meta, new_metas, tmp, n_per_item, seed * 1000 + zlib.crc32(key.encode()) % 997,
                    "C", focus=[key],
                    on_progress=(lambda d, t, b=base_done: on_progress(b + d, total)) if on_progress else None)
            meta = {}
            for lab in sorted((tmp / "labels").glob("*.txt")):
                rows = [ln.split(maxsplit=1) for ln in lab.read_text().splitlines() if ln.strip()]
                rows = [(names[int(c)], rest) for c, rest in rows]
                lab.write_text("\n".join(f"{n} {rest}" for n, rest in rows), encoding="utf-8")
                meta[lab.stem] = sorted({n for n, _ in rows if n not in BASE})
            (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cdir)
            usable = list(meta)
        for st in sorted(usable)[:n_per_item]:
            name = f"{prefix}_{key}_{st}"
            shutil.copyfile(cdir / "images" / f"{st}.jpg", out / "images" / f"{name}.jpg")
            rows = [ln.split(maxsplit=1) for ln in (cdir / "labels" / f"{st}.txt").read_text(encoding="utf-8").splitlines()
                    if ln.strip()]
            (out / "labels" / f"{name}.txt").write_text("\n".join(f"{names.index(n)} {rest}" for n, rest in rows))
        done += n_per_item
        if on_progress:
            on_progress(done, total)
    if reused:
        log(f"dùng lại ảnh ghép lưu sẵn của {len(reused)}/{len(keys)} vật ({prefix}{n_per_item})")
    return done


# ---------------------------------------------------------------------------------------------- #
# Kiểm tra

def s04_check(model_path, new_ids):
    """(điểm S04 tốt nhất, conf, số ảnh S04 bị báo nhầm vật mới, chi tiết)."""
    out = STATE / "work" / "s04.json"
    subprocess.run([sys.executable, str(OBJ / "eval_manifest.py"), "--model", str(model_path),
                    "--sessions", str(S04), "--conf", *map(str, CONFS), "--device", "0",
                    "--out", str(out)], check=True, cwd=str(OBJ),
                   env=dict(os.environ, PYTHONUTF8="1"))
    by = {round(b["conf"], 2): b["exact_match"]["ok"] for b in json.loads(out.read_text(encoding="utf-8"))["by_conf"]}
    best = max(CONFS, key=lambda c: (by[c], -CONFS.index(c)))
    # vật mới bị báo trên ảnh S04 (S04 không có vật mới nào)
    from ultralytics import YOLO
    import csv
    rows = [r for r in csv.DictReader(open(S04 / "manifest.csv", encoding="utf-8")) if r["mode"] == "photo"]
    m = YOLO(str(model_path))
    fp = 0
    for r in m.predict([str(S04 / x["image"]) for x in rows], imgsz=800, conf=best, verbose=False, stream=True):
        if any(int(c) in new_ids for c in r.obb.cls.cpu().numpy()):
            fp += 1
    return by[best], best, fp, by


def item_check(model_path, val_dir, names, keys, conf):
    """Đếm trên ảnh ghép kiểm tra: tỉ lệ ảnh đếm đúng vật mới, và món mẫu bị nhầm thành vật mới."""
    from ultralytics import YOLO
    m = YOLO(str(model_path))
    ids = {names.index(k): k for k in keys}
    stat = {k: {"n": 0, "ok": 0, "confused": {}} for k in keys}
    imgs = sorted((val_dir / "images").glob("*.jpg"))
    for img, r in zip(imgs, m.predict([str(p) for p in imgs], imgsz=800, conf=conf, verbose=False, stream=True)):
        truth = [int(ln.split()[0]) for ln in (val_dir / "labels" / f"{img.stem}.txt").read_text().splitlines() if ln.strip()]
        pred = [int(c) for c in r.obb.cls.cpu().numpy()]
        for i, k in ids.items():
            if i not in truth:
                continue
            s = stat[k]
            s["n"] += 1
            if truth.count(i) == pred.count(i):
                s["ok"] += 1
            else:
                for b in range(len(BASE)):
                    if pred.count(b) > truth.count(b):
                        s["confused"][BASE[b]] = s["confused"].get(BASE[b], 0) + 1
    return stat


# ---------------------------------------------------------------------------------------------- #

def gate(s04, fp, items):
    """(đạt cổng?, {vật: đạt?})"""
    item_ok = {k: v["n"] > 0 and v["ok"] / v["n"] >= ITEM_FLOOR for k, v in items.items()}
    return s04 >= S04_FLOOR and fp <= S04_NEW_FP_MAX and all(item_ok.values()), item_ok


def candidates(wdir, epochs):
    """Các mốc để chấm: epochN.pt (N đếm từ 0) ở nửa sau lượt train, và last.pt."""
    eps = []
    for f in wdir.glob("epoch*.pt"):
        try:
            n = int(f.stem[5:]) + 1
        except ValueError:
            continue
        if n >= max(1, epochs // 2) and n < epochs:
            eps.append((n, f))
    out = sorted(eps) + ([(epochs, wdir / "last.pt")] if (wdir / "last.pt").is_file() else [])
    return out or [(epochs, wdir / "best.pt")]


def run_once(args, names, slots, cut, base_meta, start_pt, attempt):
    work = STATE / "work" / f"a{attempt}"
    if work.exists():
        shutil.rmtree(work)
    new_train = {"_lib": str(STATE / "work" / "lib")}
    new_val = {"_lib": str(STATE / "work" / "lib")}
    for k, (tr, ho) in cut.items():
        new_train[k], new_val[k] = tr, (ho or tr)
    mult = 2 if attempt > 1 else 1
    lan = f" (lần {attempt})" if attempt > 1 else ""
    progress(args, P_COMPOSE, step=f"ghép ảnh train{lan}", force=True, attempt=attempt)
    cached_compose(names, base_meta, new_train, work / "syn_train", args.per_item * mult, 100 + attempt, "NEW",
                   args.sigs, on_progress=lambda d, t: progress(args, P_COMPOSE + (P_TRAIN - P_COMPOSE) * 0.85 * d / t,
                                                                step=f"ghép ảnh train {d}/{t}{lan}"))
    cached_compose(names, base_meta, new_val, work / "syn_val", args.val_per_item, 999, "NEWVAL", args.sigs)
    base_train = str(YOLO_B / "images" / "train")
    if args.base_frac < 1:
        # chỉ lấy một phần ảnh cũ (5 món mẫu): epoch ngắn hơn; ảnh ghép vẫn có 5 món mẫu nên không quên
        imgs = sorted(p for p in (YOLO_B / "images" / "train").iterdir() if p.suffix.lower() in (".jpg", ".png"))
        pick = random.Random(7 + attempt).sample(imgs, max(1, round(len(imgs) * args.base_frac)))
        lst = work / "base_train.txt"
        lst.write_text("\n".join(str(p) for p in sorted(pick)), encoding="utf-8")
        base_train = str(lst)
    data = {"path": str(work), "train": [base_train, str(work / "syn_train" / "images")],
            "val": [str(YOLO_B / "images" / "val"), str(work / "syn_val" / "images")],
            "names": {i: n for i, n in enumerate(names)}}
    (work / "data.yaml").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    from ultralytics import YOLO
    model = YOLO(str(start_pt))
    epochs = int(round(args.epochs * (1.6 if attempt > 1 else 1)))
    progress(args, P_TRAIN, step=f"train {epochs} epoch{lan}", force=True, epoch=0, epochs=epochs, eta_s=None)
    t0 = time.time()
    n_check = len([e for e in range(epochs) if e % SAVE_EVERY == 0 and epochs // 2 <= e + 1 < epochs]) + 1

    def on_epoch(trainer):
        ep = trainer.epoch + 1
        total = trainer.epochs
        per = (time.time() - t0) / ep
        # ước lượng còn lại: các epoch còn lại + chấm các mốc (~ 1 phút mỗi mốc) + export/gửi
        eta = per * (total - ep) + n_check * 60 + 60
        progress(args, P_TRAIN + (P_CHECK - P_TRAIN) * ep / total, force=True,
                 step=f"train epoch {ep}/{total}{lan}", epoch=ep, epochs=total, eta_s=round(eta))

    seen = {"batch": 0}

    def on_epoch_start(trainer):
        seen["batch"] = 0

    def on_batch(trainer):
        # thanh tiến trình chạy đều trong một epoch (progress() tự giãn 10 s một lần)
        seen["batch"] += 1
        nb = max(1, len(trainer.train_loader))
        done = trainer.epoch + min(1.0, seen["batch"] / nb)
        elapsed = time.time() - t0
        eta = elapsed / done * (trainer.epochs - done) + n_check * 60 + 60 if done > 0.2 else None
        progress(args, P_TRAIN + (P_CHECK - P_TRAIN) * done / trainer.epochs,
                 step=f"train epoch {trainer.epoch + 1}/{trainer.epochs}{lan}", epoch=trainer.epoch + 1,
                 epochs=trainer.epochs, eta_s=round(eta) if eta else None)

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch)
    model.add_callback("on_fit_epoch_end", on_epoch)
    model.train(data=str(work / "data.yaml"), imgsz=800, epochs=epochs, batch=4, device=args.device,
                workers=args.workers, project=str(STATE / "runs"), name=f"{args.gen}_a{attempt}", exist_ok=True,
                seed=0, optimizer="AdamW", lr0=0.0005, warmup_epochs=1, patience=max(10, epochs // 2), close_mosaic=5,
                degrees=180.0, flipud=0.5, fliplr=0.5, scale=0.3, translate=0.1, mosaic=1.0,
                hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, plots=False, freeze=args.freeze or None,
                save_period=SAVE_EVERY)
    wdir = Path(model.trainer.save_dir) / "weights"
    new_ids = {names.index(k) for k in cut}
    cands = candidates(wdir, epochs)
    # S04 lên xuống 1-2 ảnh giữa các epoch (đo 8/12, 5 vật: 88-90): chấm vài mốc, giữ mốc tốt nhất
    results = []
    for i, (ep, ck) in enumerate(cands):
        progress(args, P_CHECK + (P_PUSH - P_CHECK) * i / len(cands), force=True, eta_s=(len(cands) - i) * 60 + 60,
                 step=f"chấm mốc epoch {ep} ({i + 1}/{len(cands)}){lan}")
        s04, conf, fp, by = s04_check(ck, new_ids)
        items = item_check(ck, work / "syn_val", names, list(cut), conf)
        ok, _ = gate(s04, fp, items)
        n_ok = sum(v["ok"] for v in items.values())
        log(f"lần {attempt}, epoch {ep}: S04 {s04}/94 @ {conf} ({by}), báo nhầm vật mới {fp} ảnh, "
            f"vật mới {n_ok}/{sum(v['n'] for v in items.values())}{' ĐẠT' if ok else ''}")
        results.append(((ok, s04, n_ok, -fp, ep), ck, s04, conf, fp, items))
    key, ck, s04, conf, fp, items = max(results, key=lambda r: r[0])
    chosen = wdir / "chosen.pt"
    shutil.copyfile(ck, chosen)
    try:
        from ultralytics.utils.torch_utils import strip_optimizer
        strip_optimizer(str(chosen))
    except Exception as exc:
        log("không bỏ được optimizer khỏi model (vẫn dùng được):", exc)
    for f in wdir.glob("epoch*.pt"):                  # mỗi file ~16 MB
        f.unlink(missing_ok=True)
    log(f"lần {attempt}: chọn mốc epoch {key[-1]}: S04 {s04}/94 @ {conf}, báo nhầm vật mới {fp} ảnh, vật mới {items}")
    return chosen, s04, conf, fp, items


def check_onnx_nms(path):
    """File ONNX gửi lên Pi phải có NMS nằm sẵn bên trong (đầu ra [1, N, 7]) và là một file liền.
    Bản xuất thiếu nms=True có đầu ra thô [1, 4+1+số lớp, 13125]: Pi không giải mã được và
    báo "chưa có model" (lỗi thật 10/12). Kiểm bằng thư viện onnx (venv_train không có onnxruntime)."""
    import onnx
    path = Path(path)
    if Path(str(path) + ".data").exists() or path.with_suffix(".onnx.data").exists():
        raise RuntimeError("Export ra file .onnx.data riêng, chép lên Pi sẽ hỏng (xem export_onnx.py).")
    model = onnx.load(str(path), load_external_data=False)
    dims = [d.dim_value or d.dim_param for d in model.graph.output[0].type.tensor_type.shape.dim]
    if len(dims) != 3 or dims[-1] != 7:
        raise RuntimeError(f"ONNX xuất ra có đầu ra {dims}, cần [1, N, 7] (phải export với nms=True).")
    return dims


def export_onnx(best):
    from ultralytics import YOLO
    onnx_path = Path(YOLO(str(best)).export(format="onnx", imgsz=800, opset=12, simplify=True,
                                            nms=True, dynamic=False))
    log("ONNX đã xuất, đầu ra", check_onnx_nms(onnx_path))
    return onnx_path


def push(args, onnx, names, slots, conf, gate):
    """Gửi model (kiểm sha256) rồi mới ghi current.json: app chỉ đổi model khi file đã nằm đủ trên Pi."""
    progress(args, P_PUSH, step="gửi model lên Pi", force=True)
    sha = args.pi.put_model(onnx, f"tray_models/{args.gen}/tray_obb.onnx")
    old = args.pi.read_json("tray_models/current.json", tries=4, timeout=60)
    manifest = {"generation": args.gen, "path": f"{args.gen}/tray_obb.onnx", "sha256": sha,
                "classes": sorted(slots), "names": names, "conf": conf, "created_at": now(),
                "gate": gate, "previous": (old or {}).get("generation")}
    args.pi.write_json("tray_models/current.json", manifest)
    args.pi.prune(KEEP_GENERATIONS)     # giữ KEEP_GENERATIONS thế hệ gần nhất
    return manifest


def finish_ok(args, st, best, names, slots, gate):
    st.update(slots=slots, model=str(best), generation=args.gen, nc_model=len(names))
    (STATE / "slots.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    set_status(args, state="done", finished_at=now(), reason=f"Đạt: S04 {gate['s04']}. Pi đã dùng model mới.",
               per_item={}, progress=dict(args.sw.data.get("progress") or {}, percent=100, eta_s=None),
               step="xong")


def push_pending(args):
    """Gửi lại model đã đạt mà lần trước gửi hỏng vì mất mạng."""
    if not PENDING.is_file():
        log("không có model nào chờ gửi")
        return 0
    p = json.loads(PENDING.read_text(encoding="utf-8"))
    args.gen = p["gen"]
    args.sw = StatusWriter(args.pi, p["status"], local_copy=STATE / "last_status.json", log=log)
    try:
        push(args, Path(p["onnx"]), p["names"], p["slots"], p["conf"], p["gate"])
    except RemoteError as exc:
        log("vẫn chưa gửi được:", exc)
        return EXIT_PENDING_PUSH
    finish_ok(args, load_state(), Path(p["best"]), p["names"], p["slots"], p["gate"])
    PENDING.unlink()
    args.sw.flush()
    log("đã gửi model chờ:", args.gen)
    return 0


def go_easy():
    """Chạy như việc nền: ưu tiên CPU thấp nhất và ít luồng CPU, để người dùng vẫn dùng máy
    bình thường. GPU vẫn chạy hết sức khi rảnh; máy bận thì train chậm lại chứ máy không chậm."""
    n = max(1, min(4, (os.cpu_count() or 4) // 3))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(n))
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p       # HANDLE 64 bit, mặc định ctypes cắt thành int
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            # chỉ hạ ưu tiên CPU (Idle). KHÔNG dùng PROCESS_MODE_BACKGROUND_BEGIN: nó hạ cả ưu tiên ổ đĩa và
            # bộ nhớ, train chậm đi khoảng 50 lần (đo 8/12: 10 s/batch so với 0,2 s/batch) dù máy đang rảnh
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)   # IDLE_PRIORITY_CLASS
        except Exception:
            pass
    try:
        import cv2
        cv2.setNumThreads(n)
    except Exception:
        pass
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass


def tidy_local(keep_gen=None):
    """Dọn ổ đĩa laptop sau mỗi lượt: ảnh ghép, ảnh kéo về và các lượt train cũ (giữ model đang dùng)."""
    shutil.rmtree(STATE / "work", ignore_errors=True)
    for d in (STATE / "pull").glob("g*") if (STATE / "pull").is_dir() else []:
        shutil.rmtree(d, ignore_errors=True)
    runs = STATE / "runs"
    if not runs.is_dir():
        return
    keep = set()
    try:
        m = Path(load_state().get("model") or "")
        keep.add(m.parent.parent.name)            # .../runs/<gen>_a<n>/weights/best.pt
    except Exception:
        pass
    if PENDING.is_file():
        try:
            keep.add(Path(json.loads(PENDING.read_text("utf-8"))["best"]).parent.parent.name)
        except Exception:
            pass
    gens = sorted({d.name.split("_a")[0] for d in runs.iterdir() if d.is_dir()})
    keep_gens = set(gens[-KEEP_GENERATIONS:]) | ({keep_gen} if keep_gen else set())
    for d in runs.iterdir():
        if d.is_dir() and d.name not in keep and d.name.split("_a")[0] not in keep_gens:
            shutil.rmtree(d, ignore_errors=True)


def main():
    go_easy()
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="thư mục registered_items có sẵn (không kéo từ Pi)")
    ap.add_argument("--no-push", action="store_true", help="không ghi gì lên Pi")
    ap.add_argument("--instance", help="dùng thư mục instance trên máy này thay cho Pi (thử)")
    ap.add_argument("--host", default=PI, help="tên máy ssh của Pi (mặc định: pi)")
    ap.add_argument("--request-id", help="mã yêu cầu train từ web (chương trình trực truyền vào)")
    ap.add_argument("--push-pending", action="store_true", help="chỉ gửi lại model đã đạt còn chờ gửi")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-item", type=int, default=120)
    ap.add_argument("--freeze", type=int, default=11,
                    help="đóng băng N lớp đầu (11 = cả phần trích đặc trưng; 0 = train hết như trước 9/12)")
    ap.add_argument("--base-frac", type=float, default=0.4, help="tỉ lệ ảnh train cũ dùng mỗi lượt (0-1)")
    ap.add_argument("--val-per-item", type=int, default=25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=1, help="laptop ít RAM: 1 (2 nhanh hơn chút)")
    ap.add_argument("--exclude-cutout", nargs="*", default=[],
                    help="ảnh cắt vật lạ của SYN3 phải bỏ (vd. vật lạ đó nay đã được đăng ký)")
    args = ap.parse_args()
    STATE.mkdir(exist_ok=True)
    args.pi = make_remote(args.instance, host=args.host, log=log)
    if args.push_pending:
        return push_pending(args)
    if PENDING.is_file():
        log("bỏ model chờ gửi của lượt trước (lượt mới sẽ thay):", json.loads(PENDING.read_text("utf-8"))["gen"])
        PENDING.unlink()

    args.gen = "g" + datetime.now().strftime("%Y%m%d_%H%M%S")
    status = {"state": "running", "generation": args.gen, "started_at": now(), "items": [], "per_item": {},
              "request_id": args.request_id, "progress": {"percent": 0}, "host": os.environ.get("COMPUTERNAME")}
    args.sw = StatusWriter(args.pi, status, local_copy=STATE / "last_status.json", enabled=not args.no_push, log=log)
    progress(args, P_PULL, step="kéo ảnh đăng ký từ Pi", force=True)

    try:
        reg_dir = Path(args.local) if args.local else args.pi.pull_registered(STATE / "pull" / args.gen)
        registry = json.loads((reg_dir / "registry.json").read_text(encoding="utf-8"))
        active = {k: v for k, v in registry["items"].items() if v.get("status") == "active"}
        st = load_state()
        slots = assign_slots(st, active)
        names = names_for(st["n_slots"], slots)
        set_status(args, items=sorted(active))
        progress(args, P_PULL + 2, step="chuẩn bị", force=True)
        log("vật đang dùng:", {k: (v["name"], slots[k]) for k, v in active.items()})

        start = Path(st["model"])
        nc_model = len(BASE) + SLOT_STEP if start == BASE_MODEL else st.get("nc_model", len(BASE) + SLOT_STEP)
        if len(names) > nc_model:
            out = STATE / f"expanded_{len(names)}.pt"
            expand_head(start, len(names), out)
            start = out

        if not active:
            # chỉ còn xoá: không cần train, đưa Pi về model gốc (lớp đã xoá cũng bị app bỏ qua)
            if not args.no_push:
                args.pi.disable_manifest()
            set_status(args, state="done", finished_at=now(), reason="Không còn vật đăng ký, Pi dùng model gốc.",
                       progress={"percent": 100})
            args.sw.flush()
            return 0
        lib = STATE / "work" / "lib"
        if lib.exists():
            shutil.rmtree(lib)
        cut = make_cutouts(reg_dir, active, slots, lib)
        args.sigs = {k: item_sig(reg_dir, k, active[k], args.exclude_cutout) for k in active}
        base_meta = [m for m in json.loads((SY.LIB / "cutouts.json").read_text(encoding="utf-8"))
                     if m["file"] not in SY.read_list("exclude.txt") and m["file"] not in args.exclude_cutout]
        result = None
        for attempt in (1, 2):
            best, s04, conf, fp, items = run_once(args, names, slots, cut, base_meta, start, attempt)
            passed, item_ok = gate(s04, fp, items)
            if passed:
                result = (best, s04, conf, fp, items)
                break
        if result is None:
            per = {}
            for k, v in items.items():
                if item_ok[k]:
                    continue
                rate = v["ok"] / v["n"] if v["n"] else 0
                conf_with = max(v["confused"], key=v["confused"].get) if v["confused"] else None
                if conf_with:
                    other = (registry["items"].get(conf_with) or {}).get("name", conf_with)
                    per[k] = (f"Model hay nhầm vật này với {other} (đếm đúng {rate:.0%} ảnh kiểm tra). "
                              "Hai vật quá giống nhau là giới hạn thật.")
                else:
                    per[k] = (f"Model chưa nhận ổn vật này (đếm đúng {rate:.0%} ảnh kiểm tra, cần "
                              f"{ITEM_FLOOR:.0%}). Chụp thêm góc rồi train lại.")
            reason = []
            if s04 < S04_FLOOR:
                reason.append(f"5 món mẫu tụt còn {s04}/94 trên S04 (cần {S04_FLOOR}).")
            if fp > S04_NEW_FP_MAX:
                reason.append(f"Model báo nhầm vật mới trên {fp} ảnh S04.")
            set_status(args, state="failed", finished_at=now(), per_item=per, step="xong",
                       reason=(" ".join(reason) or "Có vật chưa đạt.") + " Pi giữ model cũ.",
                       progress=dict(args.sw.data.get("progress") or {}, percent=100, eta_s=None))
            log("KHÔNG ĐẠT, Pi giữ model cũ:", args.sw.data["reason"], per)
            args.sw.flush()
            return 0
        best, s04, conf, fp, items = result
        summary = {"s04": f"{s04}/94 @ {conf}", "s04_new_fp": fp,
                   "items": {k: f"{v['ok']}/{v['n']}" for k, v in items.items()}}
        if args.no_push:
            log("ĐẠT (không gửi):", summary)
            return 0
        onnx = export_onnx(best)
        try:
            man = push(args, onnx, names, slots, conf, summary)
        except RemoteError as exc:
            PENDING.write_text(json.dumps({"gen": args.gen, "onnx": str(onnx), "best": str(best), "names": names,
                                           "slots": slots, "conf": conf, "gate": summary,
                                           "status": args.sw.data}, ensure_ascii=False, indent=1),
                               encoding="utf-8")
            set_status(args, step="đạt, chờ Pi có mạng để gửi model")
            log("ĐẠT nhưng chưa gửi được model (", exc, "), lưu", PENDING)
            return EXIT_PENDING_PUSH
        log("đã gửi model:", man["generation"], summary)
        finish_ok(args, st, best, names, slots, summary)
        args.sw.flush()
        return 0
    except Exception as exc:
        set_status(args, state="failed", finished_at=now(), reason=f"Lỗi khi train: {exc}", step="lỗi")
        args.sw.flush(timeout=60)
        raise


if __name__ == "__main__":
    try:
        code = main()
    finally:
        try:
            tidy_local()
        except Exception as exc:          # dọn hỏng thì thôi, không đổi kết quả lượt train
            log("dọn ổ đĩa lỗi:", exc)
    sys.exit(code)
