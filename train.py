import os
from pathlib import Path
import torch
from ultralytics import YOLO

if __name__ == '__main__':
    # -------------------------------------------------------------------------
    # BẮT BUỘC TRÊN GPU ĐỜI MỚI (RTX 30/40/5090):
    # Tắt TF32 để khi amp=False, GPU mới chạy đúng chuẩn IEEE FP32 (23-bit) y hệt Tesla P100
    # -------------------------------------------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model = YOLO(r'ultralytics/cfg/models/11/yolo11-Prism/yolo11-Prism.yaml')
    # model = YOLO(r'ultralytics/cfg/models/11/yolo11.yaml')

    # 1. Tự động nhận diện đường dẫn Kaggle hoặc Local
    kaggle_data = Path('/kaggle/input/bccd-new/data.yaml')
    local_data = Path(__file__).resolve().parent / 'ultralytics' / 'data' / 'bccd_detection' / 'data.yaml'

    if kaggle_data.exists():
        data_yaml = str(kaggle_data)
    elif local_data.exists():
        data_yaml = str(local_data)
    else:
        data_yaml = r'ultralytics/data/bccd_detection/data.yaml'
    # 2. Huấn luyện với đúng 100% thông số đã giúp YOLO11-Prism chiến thắng trên Kaggle
    model.train(
        data=data_yaml,
        epochs=250,
        batch=8,
        amp=False,  # Kết hợp với allow_tf32=False ở trên để ra đúng FP32 của P100
        imgsz=640,
        device=0,
        workers=4,
        optimizer="AdamW",

        # Các thông số 아래 đây được giữ nguyên theo đúng mặc định khi bạn comment (#) trên Kaggle:
        # lr0=0.01,                    # Mặc định ngầm khi comment trên Kaggle là 0.01
        # momentum=0.937,              # Mặc định ngầm là 0.937
        # weight_decay=0.0005,         # Mặc định ngầm là 0.0005 (Không được để 0.01!)
        # warmup_epochs=3.0,           # Mặc định ngầm là 3.0
        # mosaic=1.0,                  # Mặc định ngầm là 1.0
        # close_mosaic=10,             # Mặc định ngầm là 10

        patience=50,
        seed=42,
        deterministic=True,  # Đảm bảo tính tất định
        cache=False,
        plots=True,
        project='runs/train',
        name='exp_prism_kaggle_200e'
    )