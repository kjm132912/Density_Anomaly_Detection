"""프로젝트 공통 설정."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MALL_ZIP = ROOT / "data/mall/mall_dataset.zip"
CROHD_ZIP = ROOT / "data/crohd/HT21.zip"
AIHUB_DIR = ROOT / "data/aihub/71368"
EVAL_DIR = ROOT / "data/eval"      # 비교용으로 골라낸 이미지와 정답
RESULTS_DIR = ROOT / "results"     # 모델별 예측 결과

SAMPLES_PER_DATASET = 100
AIHUB_LEVELS = ((0, 12), (13, 49), (50, 9999))   # AI Hub 71368의 Low, Mid, High 인원 기준
AIHUB_PER_LEVEL = 100
AIHUB_TEST_EVERY = 5   # 영상 5개 중 1개는 최종 시험용으로 떼어 두고 비교·학습에 쓰지 않음
DENSE_COUNT = 50   # 이 인원 이상이면 밀집 장면 (AI Hub 71368의 High 기준)
GRID = 4           # 구역별 오차를 잴 때 화면을 GRID x GRID로 나눔
WARMUP = 5         # 속도 측정 전에 미리 돌리는 횟수

FINETUNE_DIR = ROOT / "data/finetune/aihub"   # 미세조정용 이미지와 정답
FINETUNE_VAL_EVERY = 5      # 최종 시험용을 뺀 영상 5개 중 1개는 검증용
# 학습·검증 장수는 NWPU와 같게 맞춘다. 두 모델의 공식 학습 코드가 이 장수가 아니면 멈춘다
FINETUNE_SIZES = {"train": 3109, "val": 500, "test": 500}
FINETUNE_LONG_SIDE = 1280   # 1차 비교에서 두 모델 모두 원본보다 1280 이하가 더 정확했음

MOTION_METHOD = "DIS-MEDIUM"
MOTION_LONG_SIDE = 960
MOTION_SECONDS = 0.12       # 비교할 두 장면의 시간 간격. 카메라마다 초당 장수가 달라 초로 정한다
MOTION_MIN_PEOPLE = 1       # 구역 인원이 이보다 적으면 움직임 특징을 비워 둔다
