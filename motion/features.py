"""속도 지도와 밀도 지도를 합쳐 구역별 특징을 만든다. ③ 이상탐지의 입력이다."""
import cv2
import numpy as np

import config
from counting.score import grid_counts

# direction은 도 단위: 0 오른쪽, 90 아래, 180 왼쪽, -90 위
# coherence는 0~1: 1이면 모두 같은 방향, 0에 가까우면 뒤엉킴. 거의 멈춘 구역에서는 뜻이 없으니 speed와 함께 본다
FEATURES = ("people", "speed", "direction", "spread", "coherence")


def zone_features(speed: np.ndarray, density: np.ndarray) -> np.ndarray:
    """(구역 수, 특징 수) 배열을 돌려준다. 구역은 왼쪽 위부터 가로로 센다.

    speed: motion.flow.velocity의 결과 (h, w, 2), 픽셀/초
    density: 계수 모델의 밀도 지도. 칸마다 인원을 가중치로 써서 사람이 있는 곳의 움직임만 센다.
    """
    height, width = density.shape
    cells = cv2.resize(speed, (width, height), interpolation=cv2.INTER_AREA)

    def total(values: np.ndarray) -> np.ndarray:
        return grid_counts("density", density * values, width, height)

    people = total(np.ones_like(density))
    weight = np.where(people >= config.MOTION_MIN_PEOPLE, people, np.nan)
    x, y = total(cells[..., 0]) / weight, total(cells[..., 1]) / weight
    mean = total(np.linalg.norm(cells, axis=2)) / weight
    variance = total((cells ** 2).sum(axis=2)) / weight - (x ** 2 + y ** 2)
    coherence = np.hypot(x, y) / np.where(mean > 0, mean, np.nan)
    return np.stack([people, mean, np.degrees(np.arctan2(y, x)), np.sqrt(variance.clip(0)), coherence], axis=1)
