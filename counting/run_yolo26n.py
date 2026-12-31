"""YOLO26n(COCO 가중치) 비교 실행. 실행: python -m counting.run_yolo26n crohd aihub

GPU 서버의 DAD_yolo26n 환경에서 돌린다. ultralytics와 가중치는 AGPL-3.0 라이선스다.
가중치는 처음 실행할 때 ~/models/yolo26n.pt 로 내려받는다.
"""
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from counting.runner import run

CONF = 0.25      # Ultralytics 기본값
MAX_DET = 1000   # 기본값 300이면 CroHD 밀집 장면(최대 315명)이 잘린다
PERSON = 0       # COCO 클래스 번호
LONG_SIDES = (None, 1280, 960, 640)   # 입력 이미지의 긴 변. None은 원본 크기


def top_centers(boxes: np.ndarray) -> np.ndarray:
    """전신 상자 (N, 4: x1, y1, x2, y2)의 위쪽 가운데를 점 (N, 2)로 바꾼다."""
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]])


def make_predict(model: Any, long_side: int | None) -> Callable[[np.ndarray], np.ndarray]:
    def predict(image: np.ndarray) -> np.ndarray:
        longest = max(image.shape[:2])
        imgsz = min(long_side or longest, longest)   # 작은 이미지는 키우지 않는다
        result = model.predict(image, imgsz=imgsz, conf=CONF, max_det=MAX_DET, classes=[PERSON], verbose=False)[0]
        return top_centers(result.boxes.xyxy.cpu().numpy())   # 상자는 원본 이미지 좌표다

    return predict


def main(datasets: list[str]) -> None:
    from ultralytics import YOLO   # DAD에는 없으므로 여기서 불러온다

    model = YOLO(Path.home() / "models/yolo26n.pt")
    for dataset in datasets:
        for long_side in LONG_SIDES:
            label = f"YOLO26n-{long_side}" if long_side else "YOLO26n"
            run(label, dataset, "points", make_predict(model, long_side))


if __name__ == "__main__":
    main(sys.argv[1:])
