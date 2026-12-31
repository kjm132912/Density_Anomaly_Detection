import cv2
import numpy as np
import pytest

from motion.compare import errors, read_tracks
from motion.flow import METHODS, make_flow, velocity


@pytest.mark.parametrize("method", METHODS)
def test_옮긴_만큼_속도가_나온다(method):
    noise = np.random.default_rng(0).integers(0, 255, (400, 640), np.uint8)
    image = cv2.cvtColor(cv2.GaussianBlur(noise, (0, 0), 4), cv2.COLOR_GRAY2BGR)
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    moved = np.roll(image, (-2, 4), axis=(0, 1))   # 오른쪽 4, 위 2픽셀
    for long_side in (640, 320):   # 줄여서 계산해도 원본 픽셀 기준이어야 한다
        speed = velocity(make_flow(method), image, moved, 0.1, long_side)
        inside = speed[40:-40, 40:-40].reshape(-1, 2)
        assert np.median(inside, axis=0) == pytest.approx([40, -20], abs=3)


def test_사람_번호를_남겨_읽는다():
    tracks = read_tracks("1,7,10,20,4,6,1,1,1.0\n2,7,13,20,4,6,1,1,1.0\n2,8,50,60,4,6,1,3,1.0")
    assert tracks[1][7].tolist() == [12, 23] and tracks[2][7].tolist() == [15, 23]
    assert 8 not in tracks[2]   # 동상


def test_오차_계산():
    points = np.array([[10.0, 10.0]] * 3 + [[90.0, 90.0]])   # 왼쪽 위 3명, 오른쪽 아래 1명
    truth = np.array([[30.0, 0], [30, 0], [30, 0], [0, 5]])
    guess = np.array([[0.0, 30], [30, 0], [60, 0], [0, 5]])
    result = errors(points, truth, guess, 100, 100)
    assert result["angle"] == pytest.approx([90, 0, 0])      # 거의 멈춘 사람은 방향을 재지 않는다
    assert result["head"] == pytest.approx([30 * 2**0.5, 0, 30, 0])
    assert result["zone"] == pytest.approx([10])             # 평균 (30, 10)과 (30, 0)의 차이, 1명 구역은 제외
