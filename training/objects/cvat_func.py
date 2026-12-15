r"""Hàm tự gán nhãn (auto-annotation) cho CVAT, chạy model YOLO26-OBB của đồ án.

CVAT không nhận file model. Mục "AI assistance > Auto-labeling > Add your own model"
hoạt động bằng một AGENT chạy trên máy này: CVAT chỉ lưu tên và danh sách nhãn, còn ảnh
được agent kéo về, chạy model rồi gửi hộp lên. Vì vậy agent phải chạy suốt lúc bạn gán nhãn.

Agent phải chạy bằng Python có sẵn ultralytics, tức venv_train. venv_train không có pip
nên cài cvat-cli bằng Python hệ thống vào một thư mục riêng, rồi trỏ PYTHONPATH tới đó.
Chạy trong PowerShell, từ thư mục training/objects:
    python -m pip install --target D:\cvat_pkgs cvat-cli           # một lần duy nhất
    $env:PYTHONPATH = "D:\cvat_pkgs"
    $env:CVAT_ACCESS_TOKEN = "<Personal Access Token tạo trong CVAT>"
    .\venv_train\Scripts\python.exe -m cvat_cli --server-host https://app.cvat.ai `
        function create-native "Smart Locker OBB" --function-file cvat_func.py
    # in ra "Created function #<ID>"; chạy agent bằng đúng ID đó, để cửa sổ này mở:
    .\venv_train\Scripts\python.exe -m cvat_cli --server-host https://app.cvat.ai `
        function run-agent <ID> --function-file cvat_func.py
Task thuộc một Organization thì thêm --org <slug> vào cả hai lệnh (slug, không phải tên hiển thị).
Xoá model khi không dùng nữa: ... function delete <ID>.

Tham số tuỳ chọn (-p tên=kiểu:giá_trị, phải giống nhau ở create-native và run-agent):
    -p model=str:runs/obb/obb_800_b4/weights/best.pt   đường dẫn best.pt
    -p imgsz=int:800                                   phải trùng cỡ lúc train
    -p conf=float:0.25                                 ngưỡng mặc định khi CVAT không gửi
    -p names=str:vi                                    vi hoặc ascii, xem bên dưới
    -p device=str:cpu                                  mặc định để ultralytics tự chọn GPU

Tên nhãn trả về phải TRÙNG TÊN nhãn trong task CVAT (CVAT khớp theo tên). Task đang dùng
nhãn "bút bi, sổ tay, băng keo, kẹp giấy, hộp ghim" nên mặc định names=vi; nếu task dùng
but_bi, so_tay... thì thêm -p names=str:ascii.

Nhãn model đoán CHƯA phải nhãn đúng, vẫn phải soát từng ảnh (xem prelabel.py).
"""
import math
import sys
from pathlib import Path

import numpy as np
import PIL.Image

import cvat_sdk.auto_annotation as cvataa
import cvat_sdk.models as models

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # cvat-cli nạp file này theo đường dẫn, không thêm thư mục vào sys.path
    sys.path.insert(0, str(HERE))
from classes import CLASSES, VI_NAMES  # noqa: E402

DEFAULT_MODEL = HERE / "runs" / "obb" / "obb_800_b4" / "weights" / "best.pt"


def label_names(style):
    if style == "ascii":
        return list(CLASSES)
    if style == "vi":
        return [VI_NAMES[c].lower() for c in CLASSES]
    raise ValueError(f"names phải là 'vi' hoặc 'ascii', không phải {style!r}")


def obb_to_shape(label_id, cx, cy, w, h, angle_rad):
    """Hộp xoay của ultralytics (tâm, rộng, cao, góc rad) -> hộp chữ nhật xoay của CVAT.

    CVAT lưu hộp CHƯA xoay [x1, y1, x2, y2] quanh tâm, cộng góc xoay theo độ (chiều kim
    đồng hồ trên màn hình). Ultralytics dựng 4 góc bằng đúng phép xoay đó nên góc đổi
    thẳng sang độ, không đảo dấu (đã kiểm bằng cách so 4 góc hai bên, xem test).
    """
    return cvataa.rectangle(
        label_id,
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        rotation=math.degrees(angle_rad) % 360.0,
    )


class _ObbFunction:
    def __init__(self, model, imgsz, conf, names, device):
        from ultralytics import YOLO  # nạp muộn để create-native không phải đợi torch khi không cần

        model_path = Path(model).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"Không thấy model: {model_path}")
        self._model = YOLO(str(model_path), task="obb")
        self._imgsz = int(imgsz)
        self._conf = float(conf)
        self._device = device or None
        self._names = label_names(names)

    @property
    def spec(self) -> cvataa.DetectionFunctionSpec:
        return cvataa.DetectionFunctionSpec(
            labels=[cvataa.label_spec(n, i, type="rectangle") for i, n in enumerate(self._names)]
        )

    def detect(
        self, context: cvataa.DetectionFunctionContext, image: PIL.Image.Image
    ) -> list[models.LabeledShapeRequest]:
        conf = self._conf if context.conf_threshold is None else context.conf_threshold
        # CVAT đưa ảnh RGB, ultralytics coi mảng numpy là BGR (như cv2.imread lúc train).
        frame = np.ascontiguousarray(np.asarray(image.convert("RGB"))[..., ::-1])
        result = self._model.predict(
            frame, task="obb", conf=conf, imgsz=self._imgsz, device=self._device, verbose=False
        )[0]
        if result.obb is None or len(result.obb) == 0:
            return []
        shapes = []
        for (cx, cy, w, h, r), cls in zip(
            result.obb.xywhr.cpu().tolist(), result.obb.cls.int().cpu().tolist()
        ):
            if 0 <= cls < len(self._names):
                shapes.append(obb_to_shape(cls, cx, cy, w, h, r))
        return shapes


def create(
    model: str = str(DEFAULT_MODEL),
    imgsz: int = 800,
    conf: float = 0.25,
    names: str = "vi",
    device: str = "",
) -> _ObbFunction:
    return _ObbFunction(model, imgsz, conf, names, device)
