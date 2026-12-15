"""Train YOLO26n-OBB đếm đồ ngăn 1 (chạy trên PC có GPU).

    python train.py                                  # mặc định 640, 150 epoch
    python train.py --imgsz 960 --name obb_960       # nếu model bỏ sót bút

Bắt đầu từ yolo26n-obb.pt (pretrain DOTA, ultralytics tự tải về).

Augmentation chọn theo cách lắp đặt thật: camera cố định nhìn thẳng xuống, đồ vật
nằm theo đủ mọi hướng. Vì vậy xoay 0-180° và lật hai chiều đều hợp lệ. Còn phóng to
thu nhỏ chỉ để nhẹ (scale 0.3) vì khoảng cách camera tới đáy không đổi.

Kết quả ở runs/obb/<name>/weights/best.pt. Ultralytics chọn best.pt theo tập val,
mà val là phiên chụp riêng (khác ngày) nên không bị lỗi "val cùng phân phối" như
MiniFASNet. Tập test để dành, chỉ đo một lần ở evaluate_counts.py.
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "dataset" / "yolo" / "data.yaml"))
    ap.add_argument("--model", default="yolo26n-obb.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="0 = GPU đầu tiên, cpu = chạy CPU")
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4, help="Windows hay lỗi nếu quá cao")
    ap.add_argument("--name", default="obb_640")
    ap.add_argument("--resume", action="store_true", help="chạy tiếp lần train bị ngắt")
    ap.add_argument("--project", default=str(HERE / "runs" / "obb"))
    ap.add_argument("--hsv-h", type=float, default=0.015,
                    help="xoay màu; 0.1 để model bớt dựa vào màu khi phân biệt vật lạ")
    ap.add_argument("--copy-paste", type=float, default=0.0,
                    help="dán món từ ảnh khác vào (tạo thêm ca che khuất/nằm sát); thử 0.3")
    args = ap.parse_args()

    project = Path(args.project)
    if args.resume:
        last = project / args.name / "weights" / "last.pt"
        # workers được phép đổi khi chạy tiếp (giảm khi máy thiếu RAM)
        YOLO(str(last)).train(resume=True, workers=args.workers)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        workers=args.workers,
        project=str(project),
        name=args.name,
        exist_ok=False,
        seed=0,
        deterministic=True,
        # augmentation cho camera cố định nhìn xuống
        degrees=180.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.3,
        translate=0.1,
        mosaic=1.0,
        close_mosaic=15,
        hsv_h=args.hsv_h, hsv_s=0.5, hsv_v=0.3,
        copy_paste=args.copy_paste,
    )
    run_dir = Path(model.trainer.save_dir)
    (run_dir / "train_cmd.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"Xong. Model tốt nhất: {run_dir / 'weights' / 'best.pt'}")
    print(f"Đánh giá: python evaluate_counts.py --model {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
