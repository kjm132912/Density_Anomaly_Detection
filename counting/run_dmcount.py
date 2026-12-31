"""DM-Count(UCF-QNRF 가중치) 비교 실행. 실행: python -m counting.run_dmcount crohd aihub

공식 코드(https://github.com/cvlab-stonybrook/DM-Count)와 가중치는 ~/models/DM-Count 에 둔다.
"""
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from counting.point_model import LONG_SIDES   # 다른 모델과 같은 입력 크기로 재기 위함
from counting.runner import run

REPO = Path.home() / "models/DM-Count"
sys.path.append(str(REPO))
from models import vgg19  # noqa: E402  DM-Count 저장소의 models.py

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = vgg19()   # 처음 실행할 때 ImageNet VGG19 가중치를 내려받는다
weights = REPO / "pretrained_models/model_qnrf.pth"
# 옛 저장 형식이라 weights_only=False가 필요하다. 파일 안의 코드가 실행될 수 있으므로 공식 배포 파일만 쓴다.
model.load_state_dict(torch.load(weights, map_location=device, weights_only=False))
model.to(device).eval()

# 공식 test.py와 같은 ImageNet 정규화
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


@torch.no_grad()
def predict(image: np.ndarray, long_side: int | None) -> np.ndarray:
    scale = min(1.0, long_side / max(image.shape[:2])) if long_side else 1.0
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255
    x = (x - MEAN) / STD
    x = F.pad(x, (0, -width % 16, 0, -height % 16))   # 16의 배수로 오른쪽·아래를 채운다
    density = model(x)[0][0, 0]                        # 입력의 1/8 크기 밀도 지도
    return density[:(height + 7) // 8, :(width + 7) // 8].cpu().numpy()   # 채운 부분은 잘라낸다


for dataset in sys.argv[1:]:
    for long_side in LONG_SIDES:
        name = f"DM-Count-{long_side}" if long_side else "DM-Count"
        run(name, dataset, "density", partial(predict, long_side=long_side))
