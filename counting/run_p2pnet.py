"""P2PNet 비교 실행. GPU 서버의 DAD_apgcc 환경을 함께 쓴다. 학술 연구용으로만 쓸 수 있다.

실행: python -m counting.run_p2pnet crohd aihub
공식 코드 위치: ~/models/P2PNet (가중치가 안에 들어 있다)
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision

from counting.point_model import run_all_sizes

P2PNET_DIR = Path.home() / "models/P2PNet"


def load_model() -> torch.nn.Module:
    sys.path.append(str(P2PNET_DIR))
    # 공식 코드는 버전 앞 세 글자만 읽어 0.23을 0.2로 착각하고 없어진 함수를 찾는다. 불러오는 동안만 바꾼다
    version, torchvision.__version__ = torchvision.__version__, "1.0"
    from models import build_model
    from models import vgg_ as vgg
    torchvision.__version__ = version

    # 공식 코드는 개발자 PC에 있는 ImageNet 가중치를 찾는다. 아래에서 전부 덮어쓰므로 건너뛴다
    vgg16_bn = vgg.vgg16_bn
    vgg.vgg16_bn = lambda pretrained: vgg16_bn(pretrained=False)

    model = build_model(SimpleNamespace(backbone="vgg16_bn", row=2, line=2))
    weights = torch.load(P2PNET_DIR / "weights/SHTechA.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"], strict=True)   # 빠진 가중치가 있으면 멈춘다
    return model.cuda().eval()


if __name__ == "__main__":
    run_all_sizes("P2PNet", load_model(), sys.argv[1:])
