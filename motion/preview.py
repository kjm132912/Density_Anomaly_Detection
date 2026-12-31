"""영상에서 고르게 뽑은 장면에 움직임 화살표를 그려 그림 파일로 저장한다. 모니터가 없는 서버에서 확인하기 위함이다.

실행: python -m motion.preview 영상파일
"""
import sys

import cv2
import numpy as np

import config
from counting.dataset import pick_evenly
from motion.compare import MOVING
from motion.flow import make_flow, velocity

IMAGES = 10
STEP = 40            # 화살표 간격(원본 픽셀)
ARROW_SECONDS = 0.5  # 화살표 길이는 0.5초 동안 움직일 거리


def draw(image: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """초속 MOVING 픽셀 이상 움직인 곳에만 화살표를 그린다."""
    image = image.copy()
    height, width = image.shape[:2]
    h, w = speed.shape[:2]
    for y in range(STEP // 2, height, STEP):
        for x in range(STEP // 2, width, STEP):
            vector = speed[y * h // height, x * w // width]
            if np.linalg.norm(vector) >= MOVING:
                end = np.array([x, y]) + vector * ARROW_SECONDS
                cv2.arrowedLine(image, (x, y), tuple(end.astype(int).tolist()), (0, 255, 0), 2, tipLength=0.3)
    return image


def main(path: str) -> None:
    video = cv2.VideoCapture(path)
    fps, total = video.get(cv2.CAP_PROP_FPS), int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not total:
        raise SystemExit(f"영상을 열 수 없다: {path}")
    gap = max(1, round(config.MOTION_SECONDS * fps))
    print(f"초당 {fps:.1f}장, 모두 {total}장, 비교 간격 {gap}장")
    out = config.RESULTS_DIR / "motion_preview"
    out.mkdir(parents=True, exist_ok=True)
    flow = make_flow(config.MOTION_METHOD)
    for number, start in enumerate(pick_evenly(total - gap, IMAGES), 1):
        video.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = [video.read()[1] for _ in range(gap + 1)]
        if frames[-1] is None:
            print(f"{start}번째 장면을 읽지 못해 건너뜀")
            continue
        speed = velocity(flow, frames[0], frames[-1], gap / fps, config.MOTION_LONG_SIDE)
        (out / f"{number:02d}.jpg").write_bytes(cv2.imencode(".jpg", draw(frames[-1], speed))[1].tobytes())
    print(f"저장 → {out}")


if __name__ == "__main__":
    main(sys.argv[1])
