"""두 장면을 비교해 화면 곳곳의 움직임을 구한다."""
import cv2
import numpy as np

METHODS = ("Farneback", "DIS-ULTRAFAST", "DIS-FAST", "DIS-MEDIUM")


def make_flow(method: str):
    """(앞 장면, 뒤 장면) 흑백 이미지를 받아 픽셀별 이동 (h, w, 2)를 돌려주는 함수를 만든다."""
    if method == "Farneback":   # OpenCV 예제에서 쓰는 설정
        return lambda a, b: cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    preset = getattr(cv2, f"DISOPTICAL_FLOW_PRESET_{method.removeprefix('DIS-')}")
    dis = cv2.DISOpticalFlow_create(preset)
    return lambda a, b: dis.calc(a, b, None)


def to_gray(image: np.ndarray, long_side: int) -> np.ndarray:
    """흑백으로 바꾸고, 긴 변이 long_side보다 크면 줄인다."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, long_side / max(gray.shape))
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray


def velocity(flow, before: np.ndarray, after: np.ndarray, seconds: float, long_side: int) -> np.ndarray:
    """속도 지도 (h, w, 2)를 돌려준다. 단위는 원본 이미지 기준 픽셀/초이고 순서는 (가로, 세로)다."""
    moved = flow(to_gray(before, long_side), to_gray(after, long_side))
    height, width = moved.shape[:2]
    return moved * np.float32([before.shape[1] / width, before.shape[0] / height]) / seconds
