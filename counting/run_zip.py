"""ZIP-S(NWPU 가중치) 비교 실행. 실행: python -m counting.run_zip crohd aihub"""
import sys
from functools import partial

import cv2
import numpy as np
import torch

import config
from counting.point_model import LONG_SIDES   # 다른 모델과 같은 입력 크기로 재기 위함
from counting.runner import run

MODELS = config.ROOT.parent / "models"   # 공식 코드와 가중치는 레포 옆 폴더에 둠
WEIGHT = MODELS / "weights/zip_s/best_mae.pth"

sys.path.insert(0, str(MODELS / "ZIP"))   # 공식 코드의 models를 불러오기 위함
from models import get_model

# 공식 코드(datasets/crowd.py)의 정규화 값
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).cuda()
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).cuda()

model = get_model(model_info_path=str(WEIGHT)).cuda().eval()


def predict(image: np.ndarray, long_side: int | None) -> np.ndarray:
    scale = min(1.0, long_side / max(image.shape[:2])) if long_side else 1.0
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rgb = torch.from_numpy(image[:, :, ::-1].copy()).cuda()
    x = (rgb.permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
    # 공식 시험은 짧은 변이 672보다 작으면 키우지만, 작은 입력 크기를 재려고 키우지 않음
    with torch.no_grad(), torch.autocast("cuda"):   # 공식 시험 설정(--amp)
        density = model(x)
    return density[0, 0].float().cpu().numpy()


for dataset in sys.argv[1:]:
    for long_side in LONG_SIDES:
        name = f"ZIP-S-{long_side}" if long_side else "ZIP-S"
        run(name, dataset, "density", partial(predict, long_side=long_side))
