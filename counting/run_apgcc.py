"""APGCC 비교 실행. GPU 서버의 DAD_apgcc 환경에서만 돌아간다.

실행: python -m counting.run_apgcc crohd aihub
공식 코드와 가중치 위치: ~/models/APGCC, ~/models/APGCC/apgcc/output/SHHA_best.pth
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from counting.runner import run

APGCC_DIR = Path.home() / "models/APGCC/apgcc"
THRESHOLD = 0.5   # 공식 설정값
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_model() -> torch.nn.Module:
    sys.path.append(str(APGCC_DIR))   # 공식 코드에도 config.py가 있어 맨 뒤에 넣는다
    from models import build_model
    from models.backbones import vgg

    # 공식 코드는 개발자 PC에 있는 ImageNet 가중치를 찾는다. 아래에서 전부 덮어쓰므로 건너뛴다
    vgg16_bn = vgg.vgg16_bn
    vgg.vgg16_bn = lambda pretrained: vgg16_bn(pretrained=False)

    settings = yaml.safe_load((APGCC_DIR / "configs/SHHA_test.yml").read_text(encoding="utf-8"))
    model = build_model(SimpleNamespace(MODEL=SimpleNamespace(**settings["MODEL"])), training=False)
    weights = torch.load(APGCC_DIR / "output/SHHA_best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)   # 빠진 가중치가 있으면 멈춘다
    return model.cuda().eval()


@torch.inference_mode()
def predict(image: np.ndarray) -> np.ndarray:
    """머리 점 (N, 2)를 원본 이미지 좌표로 돌려준다."""
    rgb = (cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda()
    height, width = image.shape[:2]
    tensor = F.pad(tensor, (0, -width % 128, 0, -height % 128))   # 공식 방식: 오른쪽·아래를 채워 128 배수로
    output = model(tensor)
    scores = output["pred_logits"].softmax(-1)[0, :, 1]
    return output["pred_points"][0][scores > THRESHOLD].cpu().numpy()


if __name__ == "__main__":
    model = load_model()
    for dataset in sys.argv[1:]:
        run("APGCC", dataset, "points", predict)
