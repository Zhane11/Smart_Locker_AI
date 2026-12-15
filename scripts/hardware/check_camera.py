"""
Đo camera và tốc độ suy luận — chạy trên Raspberry Pi 5 (hoặc PC để đối chứng).

Trả lời hai câu hỏi còn thiếu cho báo cáo, chỉ bằng một lần chạy:

  1. Ảnh từ camera có nằm trong vùng hoạt động của MiniFASNet không?
     Model chỉ dùng được khi ảnh đủ nét và đủ tương phản. Dải đo được trên
     150 ảnh live của CelebA-Spoof (xem CLAUDE.md, Phase 2 mục 9):
         Laplacian @112 : 832 - 3584   (trung vị 1704)
         Tương phản     :  46 - 79     (trung vị 63,2)
     Webcam laptop cho lap 115 và tương phản 33,1, nằm ngoài dải, và model
     sập hoàn toàn (mặt thật chỉ được P(live) = 0,119).

  2. Mỗi model mất bao nhiêu ms một khung hình trên phần cứng thật.

Cách chạy trên Pi:
    cd ~/Smart_Locker_AI
    source venv/bin/activate
    python scripts/hardware/check_camera.py

Tuỳ chọn:
    --frames 30     so khung hinh lay mau (mac dinh 20)
    --save          luu lai cac crop vao camera_check/ de xem bang mat

Đứng trước camera như lúc mở tủ thật rồi mới chạy, đừng để khung hình trống.
"""

import argparse
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # gốc repo

# Dải tham chiếu đo trên 150 ảnh live của CelebA-Spoof (tập test)
REF = {
    "lap": (832, 3584, 1704),      # (p10, p90, trung vị)
    "contrast": (46, 79, 63.2),
    "brightness": (81, 158, 123),
}

SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "camera_check")


def parse_args():
    p = argparse.ArgumentParser(
        description="Đo chất lượng ảnh camera + tốc độ suy luận")
    p.add_argument("--frames", type=int, default=20,
                   help="Số khung hình lấy mẫu (mặc định 20)")
    p.add_argument("--save", action="store_true",
                   help="Lưu crop ra camera_check/ để xem bằng mắt")
    p.add_argument("--label", choices=["live", "spoof"], default="live",
                   help="Dang do mat that (live) hay anh gia (spoof). Ket qua "
                        "luu ra camera_check/scores_<label>.json de so sanh "
                        "va chon lai nguong cho camera nay.")
    return p.parse_args()


def _compare_with_other_label(label):
    """Khi da co ca 2 lan do (live va spoof), tim nguong tot nhat cho camera nay.

    Nguong 0.870 duoc chon tren CelebA-Spoof. Camera khac mien thi thang diem
    lech di, nhung neu live va spoof VAN TACH NHAU thi chi can chon lai nguong,
    khong can train lai. Day la viec hieu chuan diem lam viec, hoan toan chinh
    dang, mien la bao cao trung thuc la nguong nao do tren tap nao.
    """
    other = "spoof" if label == "live" else "live"
    other_path = os.path.join(SAVE_DIR, f"scores_{other}.json")
    this_path = os.path.join(SAVE_DIR, f"scores_{label}.json")
    if not os.path.exists(other_path):
        print(f"  Chua co lan do '{other}'. Chay lai voi --label {other} "
              f"de so sanh va chon nguong.")
        return

    with open(this_path) as f:
        a = json.load(f)
    with open(other_path) as f:
        b = json.load(f)
    live = sorted(a["probs"] if a["label"] == "live" else b["probs"])
    spoof = sorted(a["probs"] if a["label"] == "spoof" else b["probs"])

    print("\n" + "=" * 66)
    print("  SO SANH LIVE vs SPOOF TREN CHINH CAMERA NAY")
    print("=" * 66)
    print(f"  Live  (n={len(live):>3}): thap nhat {live[0]:.3f}  "
          f"trung vi {live[len(live) // 2]:.3f}  cao nhat {live[-1]:.3f}")
    print(f"  Spoof (n={len(spoof):>3}): thap nhat {spoof[0]:.3f}  "
          f"trung vi {spoof[len(spoof) // 2]:.3f}  cao nhat {spoof[-1]:.3f}")

    # Quet nguong, chon cai cho ACER nho nhat tren chinh du lieu camera nay
    best = (1e9, 0.5, 0.0, 0.0)
    for i in range(1, 1000):
        thr = i / 1000
        apcer = sum(1 for p in spoof if p >= thr) / len(spoof) * 100
        bpcer = sum(1 for p in live if p < thr) / len(live) * 100
        acer = (apcer + bpcer) / 2
        if acer < best[0]:
            best = (acer, thr, apcer, bpcer)
    acer, thr, apcer, bpcer = best
    print(f"\n  Nguong tot nhat cho camera nay: {thr:.3f}")
    print(f"    ACER {acer:.1f}%   APCER {apcer:.1f}%   BPCER {bpcer:.1f}%")
    print(f"  (nguong hien tai 0.870 lay tu CelebA-Spoof)")

    if live[0] > spoof[-1]:
        print("\n  Live va spoof TACH HAN nhau tren camera nay.")
        print("  Chi can doi AIService.SPOOF_THRESHOLD, KHONG can train lai.")
    elif acer < 15:
        print("\n  Co chong lan nhung van tach duoc o muc chap nhan.")
        print("  Doi nguong truoc, do lai voi nhieu mau hon roi hay quyet.")
    else:
        print("\n  Live va spoof CHONG LAN qua nhieu, doi nguong khong cuu duoc.")
        print("  Luc nay moi can fine-tune tren anh cua chinh camera nay.")


def verdict(value, key):
    lo, hi, _ = REF[key]
    if value < lo:
        return f"THAP hon dai ({lo}-{hi})"
    if value > hi:
        return f"CAO hon dai ({lo}-{hi})"
    return f"trong dai ({lo}-{hi})  OK"


def main():
    args = parse_args()

    try:
        from app.services.camera_service import CameraService
        from app.services.ai_service import AIService
    except ModuleNotFoundError as e:
        print(f"[!] Thieu module: {e.name}")
        print("    Script nay dung moi truong cua APP, khong phai cua training.")
        print("    Windows:  venv\\Scripts\\activate")
        print("    Pi:       source venv/bin/activate")
        print("    (venv_train chi de train model, khong co flask)")
        sys.exit(1)

    cam = CameraService()
    cam.start()
    print("[*] Cho camera on dinh 2 giay...")
    time.sleep(2)

    # Nap san 3 model de lan do dau tien khong bi tinh ca thoi gian load
    AIService._get_detector()
    AIService._get_recognizer()
    AIService._get_antispoof()

    laps, contrasts, brights, probs = [], [], [], []
    t_det, t_rec, t_spoof = [], [], []
    frames_kept = []
    no_face = 0

    if args.save:
        os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"[*] Lay {args.frames} khung hinh. Dung truoc camera nhu luc mo tu.\n")

    for i in range(args.frames):
        frame = cam.get_frame()
        if frame is None:
            time.sleep(0.2)
            continue

        t0 = time.perf_counter()
        dets = AIService.detect_faces(frame)
        t_det.append((time.perf_counter() - t0) * 1000)

        if not dets:
            no_face += 1
            print(f"  khung {i + 1:>2}: khong thay mat")
            time.sleep(0.15)
            continue

        # bbox = (top, right, bottom, left) — xem detect_faces(). Dien tich la
        # (right-left)*(bottom-top). Viet nham thu tu thi ra so am va max() se
        # chon mat NHO NHAT thay vi lon nhat.
        best = max(dets, key=lambda d: (d["bbox"][1] - d["bbox"][3]) *
                                       (d["bbox"][2] - d["bbox"][0]))

        t0 = time.perf_counter()
        aligned = AIService._align_face(frame, best["landmarks"])
        AIService._encode_face(aligned)
        t_rec.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        _, live_prob = AIService.check_liveness(frame, best["bbox"])
        t_spoof.append((time.perf_counter() - t0) * 1000)

        # Do dung tren crop ma model nhin thay
        crop = AIService._crop_for_antispoof(frame, best["bbox"])
        if crop is None:
            continue
        # crop dang NCHW float 0..1 -> dua ve anh 112x112 uint8 de do
        img = (crop[0].transpose(1, 2, 0) * 255).astype(np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        lap = cv2.Laplacian(gray, cv2.CV_64F).var()
        ct = float(gray.std())
        br = float(gray.mean())

        laps.append(lap)
        contrasts.append(ct)
        brights.append(br)
        probs.append(live_prob)
        # Giu lai crop de cuoi cung luu khung tot nhat va te nhat ra so sanh.
        # Day la cach nhanh nhat de biet cai gi thay doi giua hai nhom khung.
        frames_kept.append((live_prob, i + 1, img, lap, ct, br))

        print(f"  khung {i + 1:>2}: lap {lap:>7.0f}  tuong phan {ct:>5.1f}  "
              f"sang {br:>5.1f}  P(live) {live_prob:.4f}")

        if args.save:
            cv2.imwrite(os.path.join(SAVE_DIR, f"crop_{i:02d}.png"), img)

        time.sleep(0.15)

    cam.stop()

    if not laps:
        print("\n[!] Khong do duoc khung hinh nao co mat. Chay lai va dung "
              "truoc camera.")
        return

    med = statistics.median
    mlap, mct, mbr = med(laps), med(contrasts), med(brights)
    mprob = med(probs)

    print("\n" + "=" * 66)
    print("  CHAT LUONG ANH (trung vi tren "
          f"{len(laps)} khung hinh co mat)")
    print("=" * 66)
    print(f"  Do net (Laplacian @112) : {mlap:>8.0f}   {verdict(mlap, 'lap')}")
    print(f"  Tuong phan (std xam)    : {mct:>8.1f}   "
          f"{verdict(mct, 'contrast')}")
    print(f"  Do sang                 : {mbr:>8.1f}   "
          f"{verdict(mbr, 'brightness')}")
    n_pass = sum(1 for p in probs if p >= AIService.SPOOF_THRESHOLD)
    print(f"\n  P(live) trung vi        : {mprob:>8.4f}   "
          f"(nguong {AIService.SPOOF_THRESHOLD}, "
          f"CelebA live cho ~0,95)")
    print(f"  P(live) thap nhat / cao nhat: {min(probs):.4f} / {max(probs):.4f}")
    print(f"  So khung dat nguong     : {n_pass}/{len(probs)}"
          f"   (bi chan oan {(1 - n_pass / len(probs)) * 100:.1f}%)")
    if no_face:
        print(f"  Khung hinh khong thay mat: {no_face}/{args.frames}")

    # Luu khung tot nhat va te nhat de so sanh bang mat. Khi mot so khung dat
    # nguong con so khac thi hong, nguyen nhan nam o cai KHAC NHAU giua hai
    # nhom chu khong phai o model.
    if frames_kept:
        os.makedirs(SAVE_DIR, exist_ok=True)
        frames_kept.sort(key=lambda x: x[0])
        worst, bestf = frames_kept[0], frames_kept[-1]
        for tag, f in (("te_nhat", worst), ("tot_nhat", bestf)):
            path = os.path.join(
                SAVE_DIR, f"{tag}_khung{f[1]:02d}_live{f[0]:.3f}.png")
            cv2.imwrite(path, f[2])
        print(f"\n  Da luu 2 crop de so sanh vao {SAVE_DIR}/")
        print(f"    tot nhat : khung {bestf[1]}  P(live) {bestf[0]:.4f}  "
              f"lap {bestf[3]:.0f}  t.phan {bestf[4]:.1f}  sang {bestf[5]:.1f}")
        print(f"    te nhat  : khung {worst[1]}  P(live) {worst[0]:.4f}  "
              f"lap {worst[3]:.0f}  t.phan {worst[4]:.1f}  sang {worst[5]:.1f}")

    print("\n" + "=" * 66)
    print("  TOC DO SUY LUAN (trung vi, ms moi khung hinh)")
    print("=" * 66)
    if t_det:
        print(f"  RetinaFace (detect)     : {med(t_det):>7.1f} ms")
    if t_rec:
        print(f"  MobileFaceNet (align+encode): {med(t_rec):>3.1f} ms")
    if t_spoof:
        print(f"  MiniFASNet (anti-spoof) : {med(t_spoof):>7.1f} ms")
    if t_det and t_rec and t_spoof:
        total = med(t_det) + med(t_rec) + med(t_spoof)
        print(f"  {'-' * 44}")
        print(f"  Tong ca 3 model         : {total:>7.1f} ms  "
              f"({1000 / total:.1f} FPS toi da)")

    # Luu diem ra JSON de so sanh giua lan do live va lan do spoof, roi chon
    # lai nguong cho dung camera nay. Nguong 0.870 la chon tren CelebA-Spoof,
    # khong bat buoc dung cho camera khac mien.
    os.makedirs(SAVE_DIR, exist_ok=True)
    score_path = os.path.join(SAVE_DIR, f"scores_{args.label}.json")
    with open(score_path, "w") as f:
        json.dump({
            "label": args.label,
            "n": len(probs),
            "probs": [round(float(p), 4) for p in probs],
            "lap_median": round(mlap, 1),
            "contrast_median": round(mct, 1),
            "brightness_median": round(mbr, 1),
        }, f, indent=2)
    print(f"\n  Da luu diem ra {score_path}")

    _compare_with_other_label(args.label)

    print("\n" + "=" * 66)
    lap_ok = REF["lap"][0] <= mlap <= REF["lap"][1]
    ct_ok = REF["contrast"][0] <= mct <= REF["contrast"][1]
    br_ok = REF["brightness"][0] <= mbr <= REF["brightness"][1]

    if n_pass == len(probs):
        print("  KET LUAN: camera nam trong vung hoat dong cua model.")
        print("  Khong can lam gi them cho anti-spoofing.")
    elif n_pass > 0:
        # Truong hop quan trong nhat: model CHAY DUOC tren camera nay, chi la
        # dieu kien chup thay doi. Loi khong nam o model, va cung khong can
        # train lai. Phai tim ra cai gi khac nhau giua khung dat va khung hong.
        print(f"  KET LUAN: {n_pass}/{len(probs)} khung DAT nguong, cao nhat "
              f"{max(probs):.3f}.")
        print("  Model chay duoc tren camera nay. Van de la dieu kien chup")
        print("  thay doi giua cac khung, KHONG phai model hong.")
        print("  Mo 2 anh vua luu ra so sanh: khac nhau o goc mat, khoang cach,")
        print("  hay anh sang? Giu nguyen dieu kien cua khung tot nhat roi do lai.")
    else:
        print("  KET LUAN: khong khung nao dat nguong.")
        print("  Thu theo thu tu sau truoc khi nghi den train lai:")
        if not lap_ok and mlap < REF["lap"][0]:
            print("    - Lau ong kinh, chinh lai focus Pi Camera v3.")
            print("    - Ngoi cach camera 40-60cm, dung ngoi qua gan.")
        if not br_ok and mbr < REF["brightness"][0]:
            print("    - Anh bi THIEU SANG. Them den chieu thang vao mat.")
            print("      Du sang thi anh cung net hon vi thoi gian phoi ngan lai.")
        if not ct_ok and mct < REF["contrast"][0]:
            print("    - Tranh ngoi nguoc sang (cua so hoac den sau lung).")
        print("    - Do lai. Neu van hong thi moi can fine-tune model")
        print("      tren anh chup bang chinh camera nay.")
    print("=" * 66)


if __name__ == "__main__":
    main()
