"""Đo tốc độ nhận tạm (DINOv3-small + XFeat ONNX) trên Pi. Chạy riêng, KHÔNG đụng smart-locker.service.

Gói thử do --pack tạo trên PC (ảnh cắt + list.json), chép lên Pi vào /tmp rồi chạy:
    PC:  ../../venv/Scripts/python.exe bench_pi.py --pack <thư mục gói>
    Pi:  nice -n 10 ~/Smart_Locker_AI/venv/bin/python bench_pi.py --run /tmp/nt_bench --threads 2
Gói gồm: dinov3 (model.onnx + model.onnx_data), xfeat_sparse.onnx, ảnh đăng ký 20 ảnh của mỗi món
(lấy đúng kho đăng ký của eval_nhan_tam.split) và 30 ảnh thử (món thật + vật lạ).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pack(dst):
    sys.path.insert(0, str(HERE))
    import random
    import eval_nhan_tam as E
    meta = json.loads(E.META.read_text(encoding="utf-8"))["crops"]
    gallery, queries = E.split(meta)
    gallery = {k: v for k, v in gallery.items() if k in ("hop_ghim", "but_bi", "so_tay")}
    rng = random.Random(0)
    qs = [q for q in queries if q["kind"] == "sample_box"]
    fs = [q for q in queries if q["kind"] == "foreign"]
    rng.shuffle(qs)
    rng.shuffle(fs)
    pick = [(q["id"], q["identity"]) for q in qs[:20]] + [(q["id"], None) for q in fs[:10]]
    dst = Path(dst)
    (dst / "crops").mkdir(parents=True, exist_ok=True)
    for cid in {c for v in gallery.values() for c in v} | {c for c, _ in pick}:
        for suf in (".jpg", "_m.png"):
            shutil.copy(E.CROPS / f"{cid}{suf}", dst / "crops" / f"{cid}{suf}")
    for f in ("model.onnx", "model.onnx_data"):
        shutil.copy(HERE / "models" / "dinov3_small" / f, dst / f)
    shutil.copy(HERE / "models" / "xfeat" / "xfeat_sparse.onnx", dst / "xfeat_sparse.onnx")
    for f in ("nhan_tam.py", "xfeat_onnx.py", "bench_pi.py"):
        shutil.copy(HERE / f, dst / f)
    (dst / "list.json").write_text(json.dumps({"gallery": gallery, "queries": pick}), encoding="utf-8")
    print("đã gói", dst)


def run(folder, threads):
    folder = Path(folder)
    sys.path.insert(0, str(folder))
    from nhan_tam import NhanTam, load_crop, rotmask
    lst = json.loads((folder / "list.json").read_text(encoding="utf-8"))
    crops = folder / "crops"

    t0 = time.perf_counter()
    nt = NhanTam(folder / "model.onnx", folder / "xfeat_sparse.onnx", threads=threads)
    load_s = time.perf_counter() - t0

    # khởi động
    b, m = load_crop(crops, lst["queries"][0][0])
    for _ in range(3):
        nt.embed([rotmask(b, m)])
        nt.local(b)

    res = {"threads": threads, "load_s": round(load_s, 2)}
    t_dino, t_xf = [], []
    for cid, _ in lst["queries"]:
        b, m = load_crop(crops, cid)
        t0 = time.perf_counter()
        nt.embed([rotmask(b, m)])
        t_dino.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        nt.local(b)
        t_xf.append(time.perf_counter() - t0)
    res["dino_ms_per_crop"] = round(1000 * sum(t_dino) / len(t_dino), 1)
    res["xfeat_detect_ms_per_crop"] = round(1000 * sum(t_xf) / len(t_xf), 1)

    items, enroll_s = {}, {}
    for name, ids in lst["gallery"].items():
        t0 = time.perf_counter()
        items[name] = nt.enroll([load_crop(crops, c) for c in ids])
        enroll_s[name] = round(time.perf_counter() - t0, 2)
    res["enroll_s"] = enroll_s
    res["enroll_photos"] = {k: len(v) for k, v in lst["gallery"].items()}

    per_q, out = [], []
    for cid, ident in lst["queries"]:
        b, m = load_crop(crops, cid)
        t0 = time.perf_counter()
        dec = {k: [v[0], round(v[1], 3), v[2]] for k, v in nt.verify_all(b, m, items).items()}
        per_q.append(time.perf_counter() - t0)
        out.append({"id": cid, "identity": ident, "decisions": dec})
    res["verify_ms_per_region_all_items"] = round(1000 * sum(per_q) / len(per_q), 1)
    res["verify_ms_max"] = round(1000 * max(per_q), 1)
    res["n_items"] = len(items)
    try:
        import resource
        res["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:  # Windows
        pass
    right = sum(1 for o in out if all(v[0] == (k == o["identity"]) for k, v in o["decisions"].items()))
    res["decisions_correct"] = f"{right}/{len(out)}"
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (folder / f"ket_qua_threads{threads}.json").write_text(
        json.dumps({"summary": res, "detail": out}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    ap.add_argument("--run")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.pack:
        pack(a.pack)
    if a.run:
        run(a.run, a.threads)
