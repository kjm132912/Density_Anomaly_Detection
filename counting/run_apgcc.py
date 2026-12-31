"""APGCC 비교 실행. GPU 서버의 DAD_apgcc 환경에서만 돌아간다.

실행: python -m counting.run_apgcc crohd aihub
공식 코드와 가중치 위치: ~/models/APGCC, ~/models/APGCC/apgcc/output/SHHA_best.pth
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from counting.point_model import run_all_sizes

APGCC_DIR = Path.home() / "models/APGCC/apgcc"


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


if __name__ == "__main__":
    run_all_sizes("APGCC", load_model(), sys.argv[1:])
