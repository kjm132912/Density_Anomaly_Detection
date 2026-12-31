"""CLIP-EBC(ViT-B/16, NWPU 가중치) 비교 실행. 실행: python -m counting.run_clipebc crohd aihub"""
import json
import sys

import numpy as np
import torch

import config
from counting.runner import run

MODELS = config.ROOT.parent / "models"   # 공식 코드와 가중치는 레포 옆 폴더에 둠
CODE = MODELS / "CLIP-EBC"
WEIGHT = MODELS / "weights/clipebc/best_mae.pth"
WINDOW = 224   # 공식 시험 설정: 224 크기 창을 겹치지 않게 옮기며 추론

sys.path.insert(0, str(CODE))   # 공식 코드의 models, utils를 불러오기 위함
from models import get_model
from utils import sliding_window_predict

# 공식 코드(datasets/crowd.py)의 정규화 값
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()

# 공식 시험 설정: reduction 8, truncation 4, fine, average
bin_config = json.loads((CODE / "configs/reduction_8.json").read_text(encoding="utf-8"))["4"]["nwpu"]
model = get_model(
    backbone="clip_vit_b_16", input_size=WINDOW, reduction=8,
    bins=[(float(a), float(b)) for a, b in bin_config["bins"]["fine"]],
    anchor_points=[float(p) for p in bin_config["anchor_points"]["fine"]["average"]],
    prompt_type="word", num_vpt=32, vpt_drop=0.0, deep_vpt=True)
model.load_state_dict(torch.load(WEIGHT, map_location="cpu"))
model = model.cuda().eval()


def predict(image: np.ndarray) -> np.ndarray:
    rgb = torch.from_numpy(image[:, :, ::-1].copy()).cuda()
    x = (rgb.permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
    density = sliding_window_predict(model, x, WINDOW, WINDOW)
    return density[0, 0].numpy()   # 공식 함수가 CPU로 옮겨서 돌려줌


for dataset in sys.argv[1:]:
    run("CLIP-EBC", dataset, "density", predict)
