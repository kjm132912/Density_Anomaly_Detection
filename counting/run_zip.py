"""ZIP-S(NWPU 가중치) 비교 실행. 실행: python -m counting.run_zip crohd aihub"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

import config
from counting.runner import run

MODELS = config.ROOT.parent / "models"   # 공식 코드와 가중치는 레포 옆 폴더에 둠
WEIGHT = MODELS / "weights/zip_s/best_mae.pth"
MIN_SIZE = 672   # 공식 NWPU 시험 설정: 짧은 변이 672보다 작으면 키움

sys.path.insert(0, str(MODELS / "ZIP"))   # 공식 코드의 models를 불러오기 위함
from models import get_model

# 공식 코드(datasets/crowd.py)의 정규화 값
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).cuda()
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).cuda()

model = get_model(model_info_path=str(WEIGHT)).cuda().eval()


def predict(image: np.ndarray) -> np.ndarray:
    rgb = torch.from_numpy(image[:, :, ::-1].copy()).cuda()
    x = (rgb.permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
    height, width = x.shape[-2:]
    if min(height, width) < MIN_SIZE:
        scale = MIN_SIZE / min(height, width)
        x = F.interpolate(x, size=(round(height * scale), round(width * scale)), mode="bicubic", align_corners=False)
    with torch.no_grad(), torch.autocast("cuda"):   # 공식 시험 설정(--amp)
        density = model(x)
    return density[0, 0].float().cpu().numpy()


for dataset in sys.argv[1:]:
    run("ZIP-S", dataset, "density", predict)
