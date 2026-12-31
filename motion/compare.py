"""움직임 계산 방법을 CroHD의 실제 머리 이동과 비교한다.

실행: python -m motion.compare HT21-01 HT21-02
"""
import sys
import time
import zipfile

import cv2
import numpy as np

import config
from counting.dataset import pick_evenly
from counting.score import grid_counts
from motion.flow import METHODS, make_flow, velocity

FPS = 25
PAIRS = 25                       # 영상마다 비교할 장면 쌍
GAPS = (1, 3, 6)                 # 두 장면의 간격(장)
LONG_SIDES = (1280, 960, 640)
HALF = 6                         # 정답 속도는 앞뒤 6장(0.48초) 이동으로 구한다. 짧으면 상자 흔들림이 오차로 잡힌다
MOVING = 20                      # 방향은 초속 20픽셀 이상 움직인 머리로만 잰다
MIN_HEADS = 3                    # 구역 평균은 머리가 3개 이상인 구역만 잰다


def read_tracks(text: str) -> dict[int, dict[int, np.ndarray]]:
    """gt.txt를 {장면 번호: {사람 번호: 머리 중심}}으로 바꾼다. 거르는 기준은 parse_crohd_gt와 같다."""
    tracks: dict[int, dict[int, np.ndarray]] = {}
    for line in text.split():
        frame, person, x, y, w, h, _, kind, visible = map(float, line.split(","))
        if kind in (1, 2) and visible > 0:
            tracks.setdefault(int(frame), {})[int(person)] = np.array([x + w / 2, y + h / 2])
    return tracks


def zone_mean(points: np.ndarray, values: np.ndarray, width: int, height: int) -> np.ndarray:
    """머리가 충분한 구역의 평균 속도 (구역 수, 2)."""
    counts = np.zeros(config.GRID ** 2)
    sums = np.zeros((config.GRID ** 2, 2))
    for point, value in zip(points, values):
        zone = grid_counts("points", point[None], width, height).argmax()
        counts[zone] += 1
        sums[zone] += value
    enough = counts >= MIN_HEADS
    return sums[enough] / counts[enough][:, None]


def errors(points: np.ndarray, truth: np.ndarray, guess: np.ndarray, width: int, height: int) -> dict[str, np.ndarray]:
    """머리별 속도 오차, 방향 오차(도), 구역 평균 속도 오차."""
    moving = np.linalg.norm(truth, axis=1) >= MOVING
    angle = np.arctan2(guess[moving, 1], guess[moving, 0]) - np.arctan2(truth[moving, 1], truth[moving, 0])
    zones = zone_mean(points, guess, width, height) - zone_mean(points, truth, width, height)
    return {"head": np.linalg.norm(guess - truth, axis=1),
            "angle": np.abs(np.degrees(np.angle(np.exp(1j * angle)))),
            "zone": np.linalg.norm(zones, axis=1)}


def compare(video: str) -> dict[tuple, dict[str, list]]:
    """{(방법, 긴 변, 간격): 오차와 시간 목록}을 돌려준다."""
    rows: dict[tuple, dict[str, list]] = {}
    flows = {method: make_flow(method) for method in METHODS}
    with zipfile.ZipFile(config.CROHD_ZIP) as z:
        base = f"HT21/train/{video}"
        tracks = read_tracks(z.read(f"{base}/gt/gt.txt").decode())

        def read(frame: int) -> np.ndarray:
            return cv2.imdecode(np.frombuffer(z.read(f"{base}/img1/{frame:06d}.jpg"), np.uint8), cv2.IMREAD_COLOR)

        for index in pick_evenly(max(tracks) - 2 * HALF, PAIRS):
            middle = index + 1 + HALF
            first, last = tracks.get(middle - HALF, {}), tracks.get(middle + HALF, {})
            for gap in GAPS:
                start = middle - gap // 2
                before, after = read(start), read(start + gap)
                height, width = before.shape[:2]
                people = sorted(first.keys() & last.keys() & tracks.get(start, {}).keys())
                if not people:
                    continue
                points = np.array([tracks[start][p] for p in people])
                truth = np.array([last[p] - first[p] for p in people]) * FPS / (2 * HALF)
                guesses = {("움직임 없음", 0, gap): (np.zeros_like(truth), 0.0)}
                for method, flow in flows.items():
                    for long_side in LONG_SIDES:
                        began = time.perf_counter()
                        speed = velocity(flow, before, after, gap / FPS, long_side)
                        ms = (time.perf_counter() - began) * 1000
                        h, w = speed.shape[:2]
                        x = (points[:, 0] * w / width).astype(int).clip(0, w - 1)
                        y = (points[:, 1] * h / height).astype(int).clip(0, h - 1)
                        guesses[method, long_side, gap] = (speed[y, x], ms)
                for key, (guess, ms) in guesses.items():
                    row = rows.setdefault(key, {"head": [], "angle": [], "zone": [], "ms": []})
                    for name, value in errors(points, truth, guess, width, height).items():
                        row[name].extend(value)
                    row["ms"].append(ms)
    return rows


def to_table(videos: list[dict[tuple, dict[str, list]]]) -> str:
    """영상마다 평균을 낸 뒤 다시 평균 낸다. 구역 오차가 작은 순서로 적는다."""
    lines = []
    for key in videos[0]:
        zone, head = (np.mean([np.mean(v[key][name]) for v in videos]) for name in ("zone", "head"))
        angle = np.mean([np.median(v[key]["angle"]) for v in videos])
        ms = np.concatenate([v[key]["ms"] for v in videos])
        method, long_side, gap = key
        if method == "움직임 없음":
            text = f"| {method} | - | {gap} | {zone:.1f} | {head:.1f} | - | - | - |"
        else:
            text = (f"| {method} | {long_side} | {gap} | {zone:.1f} | {head:.1f} | {angle:.0f} "
                    f"| {ms.mean():.1f} | {np.percentile(ms, 95):.1f} |")
        lines.append((zone, text))
    return "\n".join(["| 방법 | 긴 변 | 간격(장) | 구역 속도 오차 | 머리 속도 오차 | 방향 오차(도) | 평균(ms) | p95(ms) |",
                      "|---|---|---|---|---|---|---|---|"] + [text for _, text in sorted(lines)])


if __name__ == "__main__":
    print(to_table([compare(video) for video in sys.argv[1:]]))
