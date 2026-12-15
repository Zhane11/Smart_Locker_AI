"""Sinh ảnh ghép (copy-paste) cho các ca model đang yếu: món bị che 1/5-1/2, món nằm sát, vật lạ.

Bản 3 (1/12). Bản 2 dán đúng màu/độ nét nhưng user thấy hộp bị bẹp, méo và chồng đồ vô lý: hộp được
xoay quanh tâm của nó rồi dời đi nên MẶT BÊN chĩa sai hướng (camera trên trần lộ mặt bên hộp về phía
tâm ảnh), hộp đè lên hộp, cuộn băng keo nằm phẳng trên hộp mà không có độ cao. Bản 3 chỉ cho phép phép
biến đổi đúng với camera nhìn thẳng xuống (xem đầu bước 3) và chỉ cho vật mỏng gác lên món khác.

Bản 2 (30/11). Bản 1 cắt món từ ảnh live 800x600 JPEG q20 cũ bằng ngưỡng màu, dán lên nền khác
phiên: viền xám, không bóng, độ nét lệch hẳn ảnh chụp thật nên đã bỏ. Bản này bám theo đúng cách
ảnh thật được tạo ra:

  * Món mẫu và vật lạ cắt từ ảnh CAP 1600x1200 GỐC của S06 (`raw/S06/full/`), cùng camera, cùng
    đèn khay, cùng chế độ chụp với lúc chạy thật. Nền là ảnh khay trống A01 cũng chụp CAP trong S06.
  * Chỉ cắt món model obb_800_clean thấy rõ (conf >= 0,7), hộp không chồng hộp món khác, không chạm
    mép khung, và lớp đó không bị model đếm dư so với manifest (dư = có hộp sai). Vùng rembg tràn ra
    ngoài hộp (vật chưa gán nhãn chạm vào) thì bỏ. Không dùng trừ nền: phơi sáng/cân bằng trắng của
    camera đổi không đều trên khung giữa các ảnh. Món dính đôi lọt qua thì loại tay ở lib/exclude.txt.
  * Tách nền bằng rembg (birefnet-general) trên vùng cắt quanh món, lưu RGBA. Trước khi dán: erode
    alpha 1 px rồi GaussianBlur 3x3 để mất viền halo.
  * Chỉ xoay 0-360° QUANH TÂM ẢNH (vị trí và hướng đi cùng nhau), bán kính ±15%, không scale (trừ món
    nằm trên cao phóng to 3-6%), không phối cảnh ngẫu nhiên. KHÔNG lật ngang/dọc (chữ sẽ bị ngược).
  * Kênh L (LAB) của món chỉnh theo độ sáng nền khay tại chỗ dán so với chỗ nó được chụp (đèn khay
    chiếu không đều, mép tối hơn giữa).
  * Bóng tiếp xúc từ alpha: dời 4-8 px, GaussianBlur 21x21, nhân (multiply) độ đậm 35%, vẽ TRƯỚC khi
    dán món. Món nằm trên món khác thì bóng dời 8 px và rơi lên món bên dưới.
  * Danh sách tay trong lib/: exclude.txt (ảnh cắt hỏng), thin.txt (vật lạ mỏng, gác lên món khác
    được), platform.txt (sách/sổ lạ, món khác đặt trọn lên được), tall.txt (món dựng đứng, không cho
    gác lên).
  * Ghép ở 1600x1200, rồi mới làm mờ nhẹ + nhiễu hạt + nén JPEG cho CẢ ảnh, cuối cùng thu về 800x600
    bằng INTER_AREA và lưu JPEG 95 giống hệt record_dataset.py. Mọi số px trong tài liệu này tính ở
    800x600; code nhân đôi khi làm ở 1600x1200.

Nhãn: hộp OBB ôm PHẦN NHÌN THẤY của món (hướng theo minAreaRect của cả món, độ dài theo phần còn
thấy), đúng quy tắc gán nhãn tay (KE_HOACH mục 5). Món nào cũng còn thấy >= 45%. Vật lạ không có hộp.

Ba bước, ba môi trường (rembg nằm ở venv riêng vì venv_train không có pip):

    .\\venv_train\\Scripts\\python.exe synth_copy_paste.py candidates          # chọn món, cần ultralytics
    .\\venv_rembg\\Scripts\\python.exe synth_copy_paste.py cutout              # tách nền, CPU, chậm
    .\\venv_rembg\\Scripts\\python.exe synth_copy_paste.py compose --n 400 --out dataset/synth/SYN3
    .\\venv_train\\Scripts\\python.exe synth_copy_paste.py compare --synth dataset/synth/SYN3

`compare` đo độ giống ảnh thật (độ nét, nhiễu, độ tin cậy của model trên món không bị che) và ghi
ảnh đặt cạnh nhau ảnh thật / ảnh ghép. ẢNH GHÉP CHỈ DÙNG ĐỂ TRAIN; giữ lại chỉ khi model train có
nó tốt hơn trên ảnh THẬT của S04.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

from classes import CLASSES

HERE = Path(__file__).resolve().parent
DS = HERE / "dataset"
RAW = DS / "raw"
LIB = DS / "synth" / "lib"
MODEL = HERE / "runs" / "obb" / "obb_800_clean" / "weights" / "best.pt"
W, H = 800, 600          # ảnh lưu (giống ảnh 800x600 của record_dataset.py)
S = 2                    # hệ số ra ảnh CAP 1600x1200, nơi ghép
FW, FH = W * S, H * S
SRC_SESSION = "S06"      # chỉ phiên TRAIN; tuyệt đối không S04/S05
BG_IMAGES = [f"S06_{i:05d}.jpg" for i in range(160, 166)]  # A01, đèn khay bật
FORBIDDEN = ("S04", "S05", "S03-C03", "pilot_val", "pilot_test")
MIN_VISIBLE = 0.45
# Hạ cấp cuối (ở 1600x1200): chỉnh bằng lệnh compare cho độ nét (Laplacian) và nhiễu khớp ảnh thật S06
SIG_LO, SIG_HI = 0.0, 0.35
NOISE_LO, NOISE_HI = 0.2, 0.7


# ============================================================== chung

def lab_blur(bgr):
    return cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 3), cv2.COLOR_BGR2LAB).astype(np.float32)


def poly_mask(shape, pts, dilate=0):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    if dilate:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return m


def read_manifest(session):
    with open(RAW / session / "manifest.csv", encoding="utf-8") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def ring_l(lab_l, alpha, own, others, inner, outer):
    """Trung vị kênh L của nền khay trong vòng quanh món (không tính món, không tính món khác)."""
    ring = (cv2.dilate(own, np.ones((2 * outer + 1,) * 2, np.uint8)) > 0) & \
           ~(cv2.dilate(own, np.ones((2 * inner + 1,) * 2, np.uint8)) > 0) & (alpha < 30) & (others == 0)
    return float(np.median(lab_l[ring])) if ring.sum() > 200 else None


# ============================================================== bước 1: chọn món

def cmd_candidates(args):
    """Chạy obb_800_clean trên S06, ghi hộp của từng ảnh và đánh dấu hộp nào cắt được.

    Không so với ảnh khay trống: phơi sáng và cân bằng trắng của camera đổi không đều trên khung giữa
    các ảnh nên trừ nền báo cả mảng khay là "có đồ". Ở bước này chỉ xét hình học; bước cutout dùng
    chính mặt nạ rembg để loại món có vật chưa gán nhãn chạm vào.
    """
    from ultralytics import YOLO
    man = read_manifest(SRC_SESSION)
    src = RAW / SRC_SESSION
    model = YOLO(str(MODEL))
    files = [n for n in sorted(man) if n not in BG_IMAGES and man[n]["mode"] == "photo"]
    images, seen = [], set()
    n_use = {c: 0 for c in CLASSES}
    for res in (model.predict(str(src / n), imgsz=800, conf=0.5, verbose=False)[0] for n in files):
        name = Path(res.path).name
        row = man[name]
        if "ban_tay" in row["tags"] or row["scenario"] == "A01":
            continue
        dets = []
        if res.obb is not None:
            for c, cf, pts in zip(res.obb.cls.int().tolist(), res.obb.conf.tolist(), res.obb.xyxyxyxy.tolist()):
                dets.append({"cls": c, "conf": cf, "poly": np.array(pts, np.float32)})
        truth = {c: int(row[c] or 0) for c in CLASSES}
        mc = {c: sum(1 for d in dets if CLASSES[d["cls"]] == c) for c in CLASSES}
        has_foreign = "vatla" in row["tags"]
        # Tin lớp của các hộp thuộc lớp c khi model đếm đúng c, hoặc đếm THIẾU c mà ảnh không có vật lạ
        # (thiếu = bỏ sót món bị che; hộp còn lại vẫn là món thật). Đếm dư thì có hộp sai, bỏ cả lớp.
        ok_cls = {c for c in CLASSES if mc[c] == truth[c] or (mc[c] < truth[c] and not has_foreign)}
        out_dets = []
        for j, d in enumerate(dets):
            core = poly_mask((H, W), d["poly"])
            others = np.zeros((H, W), np.uint8)
            for k, e in enumerate(dets):
                if k != j:
                    others |= poly_mask((H, W), e["poly"])
            p = d["poly"]
            in_frame = p[:, 0].min() > 12 and p[:, 1].min() > 12 and p[:, 0].max() < W - 13 and p[:, 1].max() < H - 13
            # Không lấy món chồng lên món khác. Món nằm sát món khác vẫn lấy: bước cutout tách mảng rembg
            # gộp hai món theo khoảng cách tới hộp từng món.
            use = (d["conf"] >= 0.7 and CLASSES[d["cls"]] in ok_cls and in_frame
                   and (core & others).sum() <= 0.01 * core.sum())
            cx, cy = d["poly"].mean(0)
            key = (row["layout"], d["cls"], round(cx / 25), round(cy / 25))
            if use and key in seen:
                use = False  # cùng bố cục chụp lại: món y hệt
            if use:
                seen.add(key)
                n_use[CLASSES[d["cls"]]] += 1
            out_dets.append({"cls": CLASSES[d["cls"]], "conf": round(d["conf"], 3),
                             "poly800": np.round(d["poly"], 1).tolist(), "use": bool(use)})
        all_ok = mc == truth or sum(truth.values()) == 0
        # mức sáng nền khay xa mọi món (phơi sáng thật khi khay có đồ), để bước ghép hạ nền khay trống về
        lum = cv2.cvtColor(res.orig_img, cv2.COLOR_BGR2LAB)[..., 0]
        busy = np.zeros((H, W), np.uint8)
        for d in dets:
            busy |= poly_mask((H, W), d["poly"], dilate=30)
        bg_level = float(np.median(lum[busy == 0])) if (busy == 0).sum() > 20000 else None
        images.append({"bg_level": bg_level, "image": name, "layout": row["layout"], "scenario": row["scenario"], "tags": row["tags"],
                       "dets": out_dets, "all_ok": bool(all_ok), "foreign_source": bool(has_foreign and all_ok)})
    LIB.mkdir(parents=True, exist_ok=True)
    (LIB / "candidates.json").write_text(json.dumps({"images": images}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(f"Món mẫu sẽ cắt: {sum(n_use.values())} {n_use}; "
          f"ảnh nguồn vật lạ: {sum(i['foreign_source'] for i in images)}")


# ============================================================== bước 2: tách nền

def cmd_cutout(args):
    from rembg import new_session, remove
    from PIL import Image
    cand = json.loads((LIB / "candidates.json").read_text(encoding="utf-8"))["images"]
    sess = new_session("birefnet-general")
    out_dir = LIB / "cutouts"
    out_dir.mkdir(parents=True, exist_ok=True)

    def mask_of(bgr):
        return np.array(remove(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), session=sess,
                               only_mask=True, post_process_mask=False))

    meta, rejected, seen_f = [], [], set()
    jobs = []
    for im in cand:
        for j, d in enumerate(im["dets"]):
            if d["use"]:
                jobs.append((im, "ref", j))
        if im["foreign_source"]:
            jobs.append((im, "scan", None))
    if args.limit:
        jobs = jobs[:args.limit]
    for n_job, (im, kind, j) in enumerate(jobs):
        full = cv2.imread(str(RAW / SRC_SESSION / "full" / im["image"]))
        lab_l = cv2.cvtColor(full, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        det_polys = [np.array(d["poly800"], np.float32) * S for d in im["dets"]]
        if kind == "ref":
            d = im["dets"][j]
            own = poly_mask((FH, FW), det_polys[j], dilate=30 * S)   # vùng cắt rộng: mặt bên, đầu bút
            others = np.zeros((FH, FW), np.uint8)
            for k, p in enumerate(det_polys):
                if k != j:
                    others |= poly_mask((FH, FW), p, dilate=1 * S)
            regions = [(own, d["cls"], f"{im['image'][:-4]}_d{j}")]
        else:
            # vật lạ: rembg trên cả ảnh, lấy vùng nổi không chạm hộp món mẫu nào
            whole_path = out_dir / f"scan_{im['image'][:-4]}.mask.png"
            if whole_path.exists():
                whole = cv2.imread(str(whole_path), cv2.IMREAD_GRAYSCALE)
            else:
                whole = cv2.resize(mask_of(full), (FW, FH))
                cv2.imwrite(str(whole_path), whole)
            whole = whole > 127
            known = np.zeros((FH, FW), np.uint8)
            for p in det_polys:
                known |= poly_mask((FH, FW), p, dilate=8 * S)
            n, lab, st, _ = cv2.connectedComponentsWithStats(whole.astype(np.uint8))
            regions, others = [], known
            for k in range(1, n):
                comp = lab == k
                if st[k, cv2.CC_STAT_AREA] < 1500 * S * S or (comp & (known > 0)).sum() > 0.05 * comp.sum():
                    continue
                x, y, w, h = st[k, :4]
                key = (im["layout"], round((x + w / 2) / 50), round((y + h / 2) / 50))
                if key in seen_f:
                    continue
                seen_f.add(key)
                regions.append((cv2.dilate(comp.astype(np.uint8), np.ones((12 * S + 1,) * 2, np.uint8)),
                                "vatla", f"{im['image'][:-4]}_f{k}"))
        for own, cls, tag in regions:
            ys, xs = np.nonzero(own)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            pad = int(max(24, 0.25 * max(x1 - x0, y1 - y0)))
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(FW, x1 + pad + 1), min(FH, y1 + pad + 1)
            crop = full[y0:y1, x0:x1]
            o = own[y0:y1, x0:x1]
            oth = others[y0:y1, x0:x1]
            kind_name = "foreign" if cls == "vatla" else "ref"
            png = out_dir / f"{kind_name}_{cls}_{tag}.png"
            mpath = out_dir / f"{kind_name}_{cls}_{tag}.mask.png"
            raw = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) if mpath.exists() else None
            if raw is None or raw.shape != crop.shape[:2]:  # mặt nạ lưu từ lần chạy có vùng cắt khác
                raw = mask_of(crop)
                cv2.imwrite(str(mpath), raw)
            fg = (raw > 127).astype(np.uint8)
            n_fg, lab_fg, st_fg, _ = cv2.connectedComponentsWithStats(fg)
            if cls != "vatla":
                # Món = các vùng rembg chạm lõi hộp của món (lấy trọn mặt bên, đầu bút nằm ngoài hộp model).
                # KHÔNG xén theo hộp: bản trước xén theo hộp + 3 px nên mất mặt bên hộp, đầu bút.
                core = poly_mask((FH, FW), det_polys[j])[y0:y1, x0:x1]
                ids = [i for i in range(1, n_fg) if ((lab_fg == i) & (core > 0)).sum() > 0.02 * st_fg[i, cv2.CC_STAT_AREA]]
                item = np.isin(lab_fg, ids)
                # rembg gộp món nằm sát nhau thành một mảng: chia mảng theo khoảng cách tới hộp từng món.
                # Khe giữa hai món giao cho món XA tâm ảnh hơn: mặt bên của nó quay về tâm, tức về phía khe.
                d_own = cv2.distanceTransform((1 - core).astype(np.uint8), cv2.DIST_L2, 5)
                c_own = np.hypot(*(det_polys[j].mean(0) - PC))
                split = False
                for k, p in enumerate(det_polys):
                    if k == j:
                        continue
                    ck = poly_mask((FH, FW), p)[y0:y1, x0:x1]
                    if not (ck.any() and (item & (ck > 0)).any()):
                        continue
                    split = True
                    d_k = cv2.distanceTransform((1 - ck).astype(np.uint8), cv2.DIST_L2, 5)
                    bias = 8 * S if c_own > np.hypot(*(p.mean(0) - PC)) else -8 * S
                    item &= (d_own - bias) < d_k
                if split:  # đường chia để lại viền mảnh của món bên cạnh: mở hình thái cắt chúng (bút vẫn dày hơn)
                    item = cv2.morphologyEx(item.astype(np.uint8), cv2.MORPH_OPEN,
                                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * S + 1,) * 2)) > 0
                n_it, lab_it, st_it, _ = cv2.connectedComponentsWithStats(item.astype(np.uint8))
                keep = [i for i in range(1, n_it) if ((lab_it == i) & (core > 0)).any()]
                item = np.isin(lab_it, keep)
                near = cv2.dilate(core, np.ones((25 * S + 1,) * 2, np.uint8)) > 0
                spill_frac = (item & ~near).sum() / max(item.sum(), 1)   # dính vật chưa gán nhãn
                # ảnh model đếm thiếu: món bị bỏ sót có thể nằm trong mảng đã chia, không tin phép chia
                touch = split and not im.get("all_ok", False)
                edge = bool(item[0].any() or item[-1].any() or item[:, 0].any() or item[:, -1].any())
                cover = item.sum() / max(core.sum(), 1)
            else:
                item = (fg > 0) & (o > 0) & (oth == 0)
                n, lab, st, _ = cv2.connectedComponentsWithStats(item.astype(np.uint8))
                if n > 1:
                    item = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                spill_frac, touch, edge, cover = 0.0, False, False, 1.0
            alpha = np.where(cv2.dilate(item.astype(np.uint8), np.ones((2 * S + 1,) * 2, np.uint8)) > 0, raw, 0).astype(np.uint8)
            a = alpha > 127
            # nền quanh món đo trên cả ảnh, cách món 18-40 px (ảnh 800) để không dính bóng của chính món
            fa = np.zeros((FH, FW), np.uint8)
            fa[y0:y1, x0:x1] = raw
            fo = np.zeros((FH, FW), np.uint8)
            fo[y0:y1, x0:x1] = (a | (o > 0))
            busy = fo.copy()
            for p in det_polys:
                busy |= poly_mask((FH, FW), p)
            src_l = ring_l(lab_l, fa, fo, (busy & (1 - fo)).astype(np.uint8), 18 * S, 40 * S)
            reason = None
            if touch:
                reason = "dính món, ảnh đếm thiếu"
            elif edge:
                reason = "vượt vùng cắt"
            elif spill_frac > 0.04:
                reason = f"tràn {spill_frac:.2f}"
            elif not 0.85 <= cover <= 1.6:  # thấp = món cụt; cao hơn 1 là mặt bên/đầu bút ngoài hộp model
                reason = f"phủ {cover:.2f}"
            elif src_l is None:
                reason = "không đo được nền quanh món"
            if reason:
                rejected.append({"file": png.name, "why": reason})
                print(f"{n_job + 1}/{len(jobs)} BỎ {png.name}: {reason}", flush=True)
                continue
            cv2.imwrite(str(png), np.dstack([crop, alpha]))
            meta.append({"file": png.name, "kind": kind_name, "cls": cls,
                         "image": im["image"], "layout": im["layout"], "area": int(a.sum()),
                         "x0": int(x0), "y0": int(y0),  # gốc vùng cắt trên ảnh 1600x1200: vị trí món lúc chụp
                         "cover": round(float(cover), 3), "spill": round(float(spill_frac), 3),
                         "src_bg_l": round(src_l, 2)})
            print(f"{n_job + 1}/{len(jobs)} {png.name} phủ {cover:.2f} tràn {spill_frac:.2f}", flush=True)
    (LIB / "cutouts.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (LIB / "cutouts_rejected.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {c: sum(1 for m in meta if m["cls"] == c) for c in CLASSES + ["vatla"]}
    print(f"Giữ {len(meta)} {by}, bỏ {len(rejected)}")
    contact_sheet(meta, out_dir, LIB / "cutouts_sheet.jpg")


def contact_sheet(meta, folder, path, tile=180, cols=10):
    tiles = []
    for m in meta:
        rgba = cv2.imread(str(folder / m["file"]), cv2.IMREAD_UNCHANGED)
        a = rgba[..., 3:4].astype(np.float32) / 255
        chk = np.indices(rgba.shape[:2]).sum(0) // 12 % 2
        board = np.where(chk[..., None] == 1, 200, 140).astype(np.float32)
        im = (rgba[..., :3] * a + board * (1 - a)).astype(np.uint8)
        sc = tile / max(im.shape[:2])
        im = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        t = np.full((tile + 16, tile, 3), 40, np.uint8)
        t[:im.shape[0], :im.shape[1]] = im
        cv2.putText(t, f"{len(tiles)} {m['cls'][:8]}", (2, tile + 12), 0, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 40))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


# ============================================================== bước 3: ghép
#
# Hình học (bản 3). Camera treo trên trần nhìn thẳng xuống, góc rộng: món có bề dày (hộp, cuộn băng keo)
# lộ MẶT BÊN về phía tâm ảnh, món càng xa tâm lộ càng nhiều (đã kiểm trên ảnh S06: hộp bên phải tâm
# lộ mặt trái, hộp bên trái lộ mặt phải). Xoay món quanh tâm của chính nó rồi dời đi chỗ khác (bản 2)
# làm mặt bên chĩa sai hướng, mắt thấy ngay là hộp bị bẹp/méo. Với camera nhìn thẳng xuống, phép biến
# đổi ĐÚNG duy nhất là xoay món quanh TÂM QUANG HỌC: món chạy trên vòng tròn cùng bán kính và tự xoay
# đúng góc đó, ảnh của nó y như chụp thật ở chỗ mới. Nên mỗi món chỉ được:
#   * xoay quanh tâm ảnh một góc bất kỳ 0-360 (vị trí và hướng món đi cùng nhau),
#   * đổi bán kính ±15% (mặt bên rộng/hẹp đi ±15%, không thấy được), món sát tâm (< 40 px) thì tự do,
#   * không scale, không phối cảnh ngẫu nhiên. Món nằm trên món khác (gần camera hơn) thì phóng to theo
#     tâm ảnh 3-6% (cả cỡ lẫn vị trí), đúng phép chiếu của vật được nâng lên.
# Chồng đồ: chỉ cho vật MỎNG (bút, sổ, sách, dao rọc giấy, kẹp bướm, vỉ bút) gác lên món khác, hoặc
# món bất kỳ đặt TRỌN trên mặt sổ/sách. Hộp gác lên hộp, cuộn băng keo nằm trên hộp thì mặt nghiêng,
# mặt bên lệch, ảnh 2D không giả được nên không sinh.

PC = np.array([FW / 2, FH / 2])   # tâm quang học (coi như giữa khung)
NEAR_C = 40 * S                   # món gần tâm hơn chừng này: mặt bên không thấy, cho xoay/đặt tự do
R_JIT = 0.15                      # đổi bán kính tối đa ±15%
MARGIN = 8 * S                    # món nằm trọn trong khung, cách mép 8 px


def rot(theta):
    """Ma trận xoay giống cv2.getRotationMatrix2D (độ, dương = ngược chiều kim đồng hồ trên ảnh)."""
    t = math.radians(theta)
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])


class Cutout:
    def __init__(self, meta, folder, thin=False, platform=False, tall=False):
        rgba = cv2.imread(str(folder / meta["file"]), cv2.IMREAD_UNCHANGED)
        self.meta = meta
        self.cls = CLASSES.index(meta["cls"]) if meta["kind"] == "ref" else None
        ys, xs = np.nonzero(rgba[..., 3] > 8)
        p = 6
        y0, y1 = max(ys.min() - p, 0), min(ys.max() + p + 1, rgba.shape[0])
        x0, x1 = max(xs.min() - p, 0), min(xs.max() + p + 1, rgba.shape[1])
        rgba = rgba[y0:y1, x0:x1]
        self.bgr = rgba[..., :3].astype(np.float32)
        a = rgba[..., 3]
        # erode alpha 1 px rồi GaussianBlur 3x3 để mất viền halo. Tính ở ảnh 800x600 (ảnh lưu), ghép ở
        # 1600x1200 nên nhân đôi: erode 2 px (nhân 5x5), blur 5x5.
        a = cv2.erode(a, np.ones((2 * S + 1, 2 * S + 1), np.uint8))
        a = cv2.GaussianBlur(a, (2 * S + 1, 2 * S + 1), 0)
        self.alpha = a.astype(np.float32) / 255
        self.src_l = meta["src_bg_l"]
        h, w = self.alpha.shape
        self.half = np.array([w / 2, h / 2])
        # tâm vùng cắt trên ảnh gốc 1600x1200 = chỗ món nằm lúc chụp
        self.anchor = np.array([meta["x0"] + x0, meta["y0"] + y0]) + self.half
        m = (self.alpha > 0.5).astype(np.uint8)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = np.concatenate(cnt)[:, 0].astype(np.float64)
        self.contour = pts[::max(1, len(pts) // 300)] - self.half
        ys, xs = np.nonzero(cv2.erode(m, np.ones((5, 5), np.uint8)))
        sel = np.random.default_rng(0).choice(len(xs), min(400, len(xs)), replace=False)
        self.inner = np.stack([xs[sel], ys[sel]], 1).astype(np.float64) - self.half
        (_, _), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        t = math.radians(ang if rw >= rh else ang + 90)
        self.axis = np.array([math.cos(t), math.sin(t)])  # hướng cạnh dài
        self.size = max(rw, rh)
        self.thin = thin          # mỏng: được gác lên món khác
        self.platform = platform  # mặt phẳng rộng (sổ, sách): món khác đặt trọn lên được
        self.tall = tall          # món dựng đứng: không cho vật khác gác lên


def warp(cut, angle, scale):
    """Xoay quanh tâm vùng cắt (+ phóng to khi món được nâng lên). Không lật, không phối cảnh."""
    h, w = cut.alpha.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    corners = cv2.transform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), M)[0]
    mn, mx = corners.min(0), corners.max(0)
    M[:, 2] -= mn
    ow, oh = int(math.ceil(mx[0] - mn[0])) + 1, int(math.ceil(mx[1] - mn[1])) + 1
    bgr = cv2.warpAffine(cut.bgr, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(cut.alpha, M, (ow, oh), flags=cv2.INTER_LINEAR, borderValue=0)
    return bgr, a, cut.half - mn


def look(arr, pts):
    x = np.clip(np.rint(pts[..., 0]).astype(np.int64), 0, arr.shape[1] - 1)
    y = np.clip(np.rint(pts[..., 1]).astype(np.int64), 0, arr.shape[0] - 1)
    return arr[y, x]


class Scene:
    def __init__(self, bg, rng, shadow_dir, target_l):
        # Camera tự phơi sáng: khay trống được đẩy lên L ~160, còn khi có đồ nền khay chỉ ~134. Hạ cả
        # ảnh nền về mức nền của một ảnh thật có đồ rồi mới cân từng món theo nền tại chỗ dán.
        lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] *= target_l / float(np.median(lab[..., 0]))
        bg = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        self.img = bg.astype(np.float32)
        self.bg_l = lab_blur(bg)[..., 0]
        self.items = []
        self.occ = np.zeros((FH, FW), np.uint8)
        self.rng = rng
        self.g = np.random.default_rng(rng.randrange(2 ** 32))
        self.shadow_dir = np.array(shadow_dir, np.float64)

    def poses(self, cut, n, lift):
        """n tư thế hợp lệ về hình học: xoay quanh tâm quang học, bán kính ±15%, nâng lift."""
        g = self.g
        th = g.uniform(0, 360, n)
        v = cut.anchor - PC
        if np.hypot(*v) < NEAR_C:
            a, r = g.uniform(0, 2 * np.pi, n), g.uniform(0, 1.5 * NEAR_C, n)
            ctr = PC + np.stack([np.cos(a) * r, np.sin(a) * r], 1) * lift
        else:
            t = np.radians(th)
            c, s = np.cos(t), np.sin(t)
            rv = np.stack([c * v[0] + s * v[1], -s * v[0] + c * v[1]], 1)
            ctr = PC + rv * (g.uniform(1 - R_JIT, 1 + R_JIT, n) * lift)[:, None]
        th = th + g.uniform(-2, 2, n)
        t = np.radians(th)
        c, s = np.cos(t)[:, None], np.sin(t)[:, None]

        def tf(p):
            x = (c * p[None, :, 0] + s * p[None, :, 1]) * lift + ctr[:, None, 0]
            y = (-s * p[None, :, 0] + c * p[None, :, 1]) * lift + ctr[:, None, 1]
            return np.stack([x, y], -1)

        cp, ip = tf(cut.contour), tf(cut.inner)
        ok = ((cp[..., 0].min(1) >= MARGIN) & (cp[..., 0].max(1) <= FW - 1 - MARGIN)
              & (cp[..., 1].min(1) >= MARGIN) & (cp[..., 1].max(1) <= FH - 1 - MARGIN))
        return th, ctr, cp, ip, ok

    def dist(self):
        if not self.items:
            return np.full((FH, FW), 1e9, np.float32)
        return cv2.distanceTransform((self.occ == 0).astype(np.uint8), cv2.DIST_L2, 5)

    def render(self, cut, theta, ctr, lift):
        bgr, a, anc = warp(cut, theta, lift)
        x, y = (np.asarray(ctr) - anc).round().astype(int)
        h, w = a.shape
        if x < 0 or y < 0 or x + w > FW or y + h > FH:
            return None
        m = np.zeros((FH, FW), bool)
        m[y:y + h, x:x + w] = a > 0.5
        return {"cut": cut, "bgr": bgr, "a": a, "x": x, "y": y, "mask": m, "lift": lift}

    def visible(self, i, extra=None):
        m = self.items[i]["mask"].copy()
        for q in self.items[i + 1:]:
            m &= ~q["mask"]
        if extra is not None:
            m &= ~extra
        return m.sum() / max(self.items[i]["mask"].sum(), 1)

    def ok(self, c, need=MIN_VISIBLE):
        return all(self.visible(i, c["mask"]) >= need for i, it in enumerate(self.items) if it["cut"].cls is not None)

    def paste(self, c):
        x, y, a, bgr, cut = c["x"], c["y"], c["a"], c["bgr"], c["cut"]
        h, w = a.shape
        roi = self.img[y:y + h, x:x + w]
        # 1) bóng tiếp xúc: alpha dời 4-8 px (ảnh 800), mờ 21x21, multiply 35%. Món được nâng lên thì
        #    bóng rơi xa hơn (8 px).
        d = self.shadow_dir * (8 * S / max(np.hypot(*self.shadow_dir), 1e-6) if c["lift"] > 1 else 1)
        dx, dy = int(round(d[0])), int(round(d[1]))
        sh = np.zeros((FH, FW), np.float32)
        sx, sy = x + dx, y + dy
        x0, y0 = max(sx, 0), max(sy, 0)
        x1, y1 = min(sx + w, FW), min(sy + h, FH)
        if x1 > x0 and y1 > y0:
            sh[y0:y1, x0:x1] = a[y0 - sy:y1 - sy, x0 - sx:x1 - sx]
        k = 21 * S + (1 - S % 2)
        sh = cv2.GaussianBlur(sh, (k, k), 0)
        self.img *= (1 - 0.35 * sh)[..., None]
        # 2) cân kênh L của món theo nền khay tại chỗ dán
        tgt_l = float(np.median(self.bg_l[y:y + h, x:x + w][a > 0.5]))
        lab = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] = np.clip(lab[..., 0] * (tgt_l / max(cut.src_l, 1)), 0, 255)
        obj = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        # 3) dán theo alpha
        roi[:] = roi * (1 - a[..., None]) + obj * a[..., None]
        self.items.append(c)
        self.occ |= c["mask"].astype(np.uint8)

    def finish(self, rng):
        """Hạ cấp CẢ ảnh, chỉ ở bước cuối: mờ nhẹ, nhiễu hạt, JPEG như camera, rồi thu về 800x600."""
        img = self.img
        sig = rng.uniform(SIG_LO, SIG_HI)
        if sig > 0.05:
            img = cv2.GaussianBlur(img, (0, 0), sig)
        img = img + np.random.normal(0, rng.uniform(NOISE_LO, NOISE_HI), img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        q = rng.randint(85, 95)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def _commit(sc, cands):
    """Thử lần lượt các tư thế (cut, theta, ctr, lift, check) đã lọc thô, dán cái đầu tiên đạt kiểm tra kỹ."""
    for cut, th, ctr, lift, check in cands:
        it = sc.render(cut, th, ctr, lift)
        if it is None or not check(it):
            continue
        sc.paste(it)
        return it
    return None


def place_free(sc, cut, gap=10 * S, n=800):
    """Đặt món lên khay, cách món khác >= gap."""
    th, ctr, cp, ip, ok = sc.poses(cut, n, 1.0)
    if sc.items:
        ok &= (look(sc.dist(), cp).min(1) >= gap) & (look(sc.occ, ip).max(1) == 0)
    idx = sc.g.permutation(np.flatnonzero(ok))[:20]
    return _commit(sc, [(cut, th[i], ctr[i], 1.0, lambda it: not (it["mask"] & (sc.occ > 0)).any()) for i in idx])


def place_touch(sc, cuts, align=None, n=1200):
    """Đặt một món (chọn trong cuts) nằm SÁT món đã có: khe 0,5-8 px, không chồng. align = trục cần
    song song (nhiều hộp xếp hàng), None = hướng nào cũng được."""
    dt = sc.dist()
    found = []
    for cut in cuts:
        th, ctr, cp, ip, ok = sc.poses(cut, n, 1.0)
        gap = look(dt, cp).min(1)
        ok &= (gap >= 1) & (gap <= 8 * S) & (look(sc.occ, ip).max(1) == 0)
        if align is not None:
            t = np.radians(th)
            ax = np.stack([np.cos(t) * cut.axis[0] + np.sin(t) * cut.axis[1],
                           -np.sin(t) * cut.axis[0] + np.cos(t) * cut.axis[1]], 1)
            ok &= np.abs(ax @ align) >= math.cos(math.radians(12))
        found += [(cut, th[i], ctr[i]) for i in np.flatnonzero(ok)]
    sc.rng.shuffle(found)
    return _commit(sc, [(c, t, p, 1.0, lambda it: not (it["mask"] & (sc.occ > 0)).any()) for c, t, p in found[:20]])


def place_over(sc, base_i, cuts, lo=0.20, hi=0.55, inside=False, n=1500):
    """Gác vật mỏng lên một phần món base_i (che lo-hi diện tích), hoặc đặt trọn món lên mặt sổ/sách
    (inside). Món nằm trên cao hơn nên phóng to theo tâm ảnh (lift)."""
    base = sc.items[base_i]
    bm = base["mask"].astype(np.uint8)
    others = ((sc.occ > 0) & ~base["mask"]).astype(np.uint8)
    if inside:
        bm_in = cv2.erode(bm, np.ones((12 * S + 1,) * 2, np.uint8))
    found = []
    for cut in cuts:
        lift = 1.03 if inside else 1 + sc.g.uniform(0.03, 0.06)
        th, ctr, cp, ip, ok = sc.poses(cut, n, lift)
        if inside:
            ok &= look(bm_in, cp).min(1) > 0
        else:
            on = look(bm, ip).mean(1)
            ok &= (on > 0.05) & (on < 0.95)
        ok &= (look(others, ip).max(1) == 0) & (look(others, cp).max(1) == 0)
        found += [(cut, th[i], ctr[i], lift) for i in np.flatnonzero(ok)]
    sc.rng.shuffle(found)

    def check(it):
        occ = 1 - sc.visible(base_i, it["mask"])
        if base["cut"].cls is not None and not (lo <= occ <= hi):
            return False
        return not (it["mask"] & others.astype(bool)).any() and sc.ok(it)

    return _commit(sc, [(c, t, p, l, check) for c, t, p, l in found[:40]])


def pick(pools, rng, cls=None):
    if cls is None:
        cls = rng.choice([c for c in range(len(CLASSES)) if pools[c]])
    return rng.choice(pools[cls])


def some(pool, rng, k=6):
    return rng.sample(pool, min(k, len(pool)))


def layout_che(sc, pools):
    """Một món bị che 20-55%: vật mỏng (bút, sổ, sách, kẹp bướm...) gác lên, hoặc món nằm trọn trên sổ."""
    rng = sc.rng
    if rng.random() < 0.3:  # món đặt trên sổ/sách: sổ (hoặc sách lạ) là món bị che
        plat = [c for c in pools["all"] if c.platform]
        if not place_free(sc, rng.choice(plat)):
            return False
        top = [c for c in pools["all"] if not c.platform and c.size < 0.6 * sc.items[0]["cut"].size]
        ok = place_over(sc, 0, some(top, rng), inside=True) is not None
    else:
        flat = [c for c in pools["all"] if c.cls is not None and not c.tall]
        if not place_free(sc, rng.choice(flat)):
            return False
        ok = False
        for _ in range(rng.choice([1, 1, 2])):
            occ = pools["thin_ref"] if rng.random() < 0.5 else pools["thin_f"]
            ok |= place_over(sc, 0, some(occ, rng)) is not None
    if ok and rng.random() < 0.4:
        place_free(sc, pick(pools, rng))
    return ok and any(it["cut"].cls is not None for it in sc.items)


def layout_sat(sc, pools):
    """2-4 món nằm sát nhau (khe 0-8 px). 60% xếp song song như người dùng hay xếp hộp thành hàng."""
    rng = sc.rng
    cls = rng.choice([c for c in range(len(CLASSES)) if pools[c]])
    same = rng.random() < 0.75
    n = 2 if CLASSES[cls] == "so_tay" else rng.choice([2, 2, 3, 3, 4])
    first = place_free(sc, pick(pools, rng, cls))
    if first is None:
        return False
    for _ in range(n - 1):
        pool = pools[cls] if same else [c for c in pools["all"] if c.cls is not None]
        used = {id(it["cut"]) for it in sc.items}
        pool = [c for c in pool if id(c) not in used] or pool  # tránh dán đúng một ảnh cắt hai lần
        align = None
        if rng.random() < 0.6:
            # trục của món đầu sau khi đặt: lấy lại từ minAreaRect của mặt nạ
            ys, xs = np.nonzero(first["mask"])
            (_, _), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            t = math.radians(ang if rw >= rh else ang + 90)
            align = np.array([math.cos(t), math.sin(t)])
        if place_touch(sc, some(pool, rng), align) is None and place_touch(sc, some(pool, rng)) is None:
            break
    return len(sc.items) >= 2


def layout_tron(sc, pools):
    """Ảnh trộn: vài món rời, có thể có món nằm sát và một món bị gác."""
    rng = sc.rng
    for _ in range(rng.randint(2, 4)):
        place_free(sc, pick(pools, rng))
    if sc.items and rng.random() < 0.5:
        place_touch(sc, some([c for c in pools["all"] if c.cls is not None], rng))
    refs = [i for i, it in enumerate(sc.items) if it["cut"].cls is not None and not it["cut"].tall]
    if refs and rng.random() < 0.5:
        place_over(sc, rng.choice(refs), some(pools["thin"], rng))
    return sum(1 for it in sc.items if it["cut"].cls is not None) >= 2


def layout_vatla(sc, pools):
    """Vật lạ thật (cắt từ S06) đặt rời, nằm sát hoặc gác lên món mẫu; 1/4 số ảnh chỉ có vật lạ."""
    rng = sc.rng
    only = rng.random() < 0.25
    if not only:
        for _ in range(rng.randint(1, 3)):
            place_free(sc, pick(pools, rng))
    for _ in range(rng.randint(1, 2)):
        r = rng.random()
        refs = [i for i, it in enumerate(sc.items) if it["cut"].cls is not None and not it["cut"].tall]
        thin_f = pools["thin_f"]
        if refs and r < 0.3 and thin_f:
            place_over(sc, rng.choice(refs), some(thin_f, rng))
        elif sc.items and r < 0.6:
            place_touch(sc, some(pools["foreign"], rng))
        else:
            place_free(sc, rng.choice(pools["foreign"]))
    return any(it["cut"].cls is None for it in sc.items)


LAYOUTS = {"che": layout_che, "sat": layout_sat, "tron": layout_tron, "vatla": layout_vatla}


def visible_box(sc, i):
    """OBB ôm phần nhìn thấy: hướng theo minAreaRect của cả món, độ dài theo phần còn thấy."""
    full = sc.items[i]["mask"]
    vis = full.copy()
    for q in sc.items[i + 1:]:
        vis &= ~q["mask"]
    ys, xs = np.nonzero(full)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    t = math.radians(ang)
    u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    ys, xs = np.nonzero(vis)
    d = np.stack([xs + 0.5, ys + 0.5], 1) - [cx, cy]
    a, b = d @ u, d @ v
    c = np.array([cx, cy])
    return np.array([c + a.min() * u + b.min() * v, c + a.max() * u + b.min() * v,
                     c + a.max() * u + b.max() * v, c + a.min() * u + b.max() * v]) / S


def read_list(name):
    p = LIB / name
    if not p.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in p.read_text(encoding="utf-8").splitlines()} - {""}


def cmd_compose(args):
    for f in FORBIDDEN:
        if f in str(args.out):
            raise SystemExit("Không ghi ảnh ghép vào thư mục val/test")
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    meta = json.loads((LIB / "cutouts.json").read_text(encoding="utf-8"))
    excl = set(args.exclude) | read_list("exclude.txt")      # cutout loại tay sau khi xem cutouts_sheet.jpg
    thin_f = read_list("thin.txt")                          # vật lạ mỏng (gác lên món khác được)
    plat_f = read_list("platform.txt")                      # vật lạ phẳng rộng (sách, sổ nhỏ)
    tall = read_list("tall.txt")                            # món dựng đứng
    meta = [m for m in meta if m["file"] not in excl]
    folder = LIB / "cutouts"
    cuts = [Cutout(m, folder,
                   thin=m["cls"] in ("but_bi", "so_tay") or m["file"] in thin_f or m["file"] in plat_f,
                   platform=m["cls"] == "so_tay" or m["file"] in plat_f, tall=m["file"] in tall) for m in meta]
    pools = {c: [k for k in cuts if k.cls == c] for c in range(len(CLASSES))}
    pools["foreign"] = [k for k in cuts if k.cls is None]
    pools["thin"] = [k for k in cuts if k.thin]
    pools["thin_ref"] = [k for k in cuts if k.thin and k.cls is not None]
    pools["thin_f"] = [k for k in cuts if k.thin and k.cls is None]
    pools["all"] = cuts
    print("Món dùng:", {CLASSES[c]: len(pools[c]) for c in range(len(CLASSES))}, "vật lạ:", len(pools["foreign"]),
          "mỏng:", len(pools["thin"]), "mặt phẳng:", sum(c.platform for c in cuts))
    bgs = [cv2.imread(str(RAW / SRC_SESSION / "full" / b)) for b in BG_IMAGES]
    cand = json.loads((LIB / "candidates.json").read_text(encoding="utf-8"))["images"]
    levels = [im["bg_level"] for im in cand if im["bg_level"]]  # nền khay xa món trong ảnh thật có đồ
    mix = [(k, float(v)) for k, v in (kv.split(":") for kv in args.mix.split(","))]
    if not pools["foreign"]:
        mix = [m for m in mix if m[0] != "vatla"]
    quota = []
    for k, w in mix:
        quota += [k] * round(args.n * w)
    quota = (quota + [mix[0][0]] * args.n)[:args.n]
    rng.shuffle(quota)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rows, done = [], 0
    while done < args.n:
        kind = quota[done]
        # bóng ảnh thật đổ xuống-phải (đèn khay lệch về phía trên-trái), giữ hướng đó, dời 4-8 px
        d = rng.randint(4, 8) * S
        ang = math.radians(rng.uniform(25, 75))
        sc = Scene(rng.choice(bgs), rng, (d * math.cos(ang), d * math.sin(ang)),
                   rng.choice(levels) * rng.uniform(0.95, 1.05))
        if not LAYOUTS[kind](sc, pools):
            continue
        refs = [i for i, it in enumerate(sc.items) if it["cut"].cls is not None]
        vis = [sc.visible(i) for i in refs]
        if vis and min(vis) < MIN_VISIBLE:
            continue
        img = sc.finish(rng)
        name = f"{args.prefix}_{done + 1:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines, labels = [], []
        for i in refs:
            box = visible_box(sc, i)
            labels.append((sc.items[i]["cut"].cls, box))
            pts = np.clip(box / [W, H], 0, 1)
            lines.append(f"{sc.items[i]['cut'].cls} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
        counts = [sum(1 for c, _ in labels if c == k) for k in range(len(CLASSES))]
        rows.append({"image": f"{name}.jpg", "kind": kind, **dict(zip(CLASSES, counts)),
                     "foreign": sum(1 for it in sc.items if it["cut"].cls is None),
                     "visible": ";".join(f"{v:.2f}" for v in vis),
                     "sources": ";".join(it["cut"].meta["file"] for it in sc.items)})
        if done < 24:
            dbg = img.copy()
            for c, box in labels:
                cv2.polylines(dbg, [np.round(box).astype(np.int32)], True, (0, 0, 255), 1)
            cv2.imwrite(str(out / f"debug_{name}.jpg"), dbg)
        done += 1
    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    kinds = {k: sum(1 for r in rows if r["kind"] == k) for k, _ in mix}
    print(f"{len(rows)} ảnh -> {out}  {kinds}  số món {({c: sum(r[c] for r in rows) for c in CLASSES})}")


# ============================================================== bước 4: so với ảnh thật

def noise_sigma(gray):
    """Ước lượng nhiễu (Immerkær 1996), chỉ trên vùng phẳng."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(gray.astype(np.float32), -1, k))
    flat = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 2), cv2.CV_32F)
    sel = np.abs(flat) <= np.percentile(np.abs(flat), 50)
    return float(math.sqrt(math.pi / 2) * r[sel].mean() / 6)


def image_stats(path):
    g = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
    return {"lap": float(cv2.Laplacian(g, cv2.CV_64F).var()), "noise": noise_sigma(g), "mean": float(g.mean())}


def cmd_compare(args):
    from ultralytics import YOLO
    real = sorted((RAW / SRC_SESSION).glob("S06_*.jpg"))
    synth_dir = Path(args.synth)
    synth = sorted((synth_dir / "images").glob("*.jpg"))
    rs = [image_stats(p) for p in real]
    ss = [image_stats(p) for p in synth]
    rep = {}
    for k in ("lap", "noise", "mean"):
        rep[k] = {"real_median": round(float(np.median([s[k] for s in rs])), 2),
                  "synth_median": round(float(np.median([s[k] for s in ss])), 2)}
        print(f"{k:6s} thật {rep[k]['real_median']:8.2f}   ghép {rep[k]['synth_median']:8.2f}")
    # độ tin cậy của model trên món KHÔNG bị che: ảnh ghép giống thật thì model nhận như ảnh thật
    model = YOLO(str(MODEL))
    meta = {r["image"]: r for r in csv.DictReader(open(synth_dir / "meta.csv", encoding="utf-8"))}
    confs, hit, tot = [], 0, 0
    for res in (model.predict(str(p), imgsz=800, conf=0.1, verbose=False)[0] for p in synth):  # từng ảnh: list = 1 batch
        name = Path(res.path).name
        lbl = (synth_dir / "labels" / (name[:-4] + ".txt")).read_text().splitlines()
        vis = [float(v) for v in meta[name]["visible"].split(";")] if meta[name]["visible"] else []
        pred = [] if res.obb is None else list(zip(res.obb.cls.int().tolist(), res.obb.conf.tolist(),
                                                     res.obb.xyxyxyxy.tolist()))
        for line, v in zip(lbl, vis):
            if v < 0.99:
                continue
            p = line.split()
            gt = np.array([float(x) for x in p[1:]]).reshape(4, 2) * [W, H]
            best = 0.0
            for c, cf, pts in pred:
                if c == int(p[0]):
                    inter, _ = cv2.intersectConvexConvex(gt.astype(np.float32), np.array(pts, np.float32))
                    iou = inter / (cv2.contourArea(gt.astype(np.float32)) + cv2.contourArea(np.array(pts, np.float32)) - inter + 1e-6)
                    if iou > 0.5:
                        best = max(best, cf)
            confs.append(best)
            tot += 1
            hit += best >= 0.5
    rep["model_unoccluded"] = {"items": tot, "recall_at_0.5": round(hit / max(tot, 1), 3),
                               "median_conf": round(float(np.median(confs)), 3) if confs else None}
    print("model obb_800_clean trên món không bị che của ảnh ghép:", rep["model_unoccluded"])
    (synth_dir / "compare.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    # ảnh đặt cạnh nhau: hàng trên ảnh thật S06, hàng dưới ảnh ghép
    rr = random.Random(0)
    top = [cv2.resize(cv2.imread(str(p)), (400, 300)) for p in rr.sample(real, 4)]
    bot = [cv2.resize(cv2.imread(str(p)), (400, 300)) for p in rr.sample(synth, 4)]
    for t in top:
        cv2.putText(t, "THAT", (8, 24), 0, 0.7, (0, 255, 255), 2)
    for t in bot:
        cv2.putText(t, "GHEP", (8, 24), 0, 0.7, (0, 255, 255), 2)
    cv2.imwrite(str(synth_dir / "that_vs_ghep.jpg"), np.vstack([np.hstack(top), np.hstack(bot)]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("candidates")
    c = sub.add_parser("cutout")
    c.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("compose")
    c.add_argument("--n", type=int, default=400)
    c.add_argument("--out", default=str(DS / "synth" / "SYN3"))
    c.add_argument("--prefix", default="SYN3")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--mix", default="che:0.4,sat:0.3,tron:0.1,vatla:0.2")
    c.add_argument("--exclude", nargs="*", default=[], help="tên file cutout loại tay sau khi xem sheet")
    c = sub.add_parser("compare")
    c.add_argument("--synth", required=True)
    args = ap.parse_args()
    {"candidates": cmd_candidates, "cutout": cmd_cutout, "compose": cmd_compose, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
