"""APGCC와 P2PNet이 함께 쓰는 추론 코드. 두 모델은 전처리와 출력 형식이 같다."""
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from counting.runner import run

THRESHOLD = 0.5   # 두 모델의 공식 설정값
LONG_SIDES = (None, 1280, 960, 640)   # 입력 이미지의 긴 변. None은 원본 크기
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def make_predict(model: torch.nn.Module, long_side: int | None) -> Callable[[np.ndarray], np.ndarray]:
    @torch.inference_mode()
    def predict(image: np.ndarray) -> np.ndarray:
        """머리 점 (N, 2)를 원본 이미지 좌표로 돌려준다."""
        scale = min(1.0, long_side / max(image.shape[:2])) if long_side else 1.0
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rgb = (cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda()
        height, width = image.shape[:2]
        tensor = F.pad(tensor, (0, -width % 128, 0, -height % 128))   # 공식 평가 방식: 오른쪽·아래를 채워 128 배수로
        output = model(tensor)
        scores = output["pred_logits"].softmax(-1)[0, :, 1]
        return output["pred_points"][0][scores > THRESHOLD].cpu().numpy() / scale

    return predict


def run_all_sizes(name: str, model: torch.nn.Module, datasets: list[str]) -> None:
    for dataset in datasets:
        for long_side in LONG_SIDES:
            label = f"{name}-{long_side}" if long_side else name
            run(label, dataset, "points", make_predict(model, long_side))
