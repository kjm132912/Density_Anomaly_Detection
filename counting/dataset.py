"""비교용 이미지와 정답을 골라 data/eval/<데이터셋>/ 에 저장한다.

실행: python -m counting.dataset mall crohd aihub
"""
import io
import json
import random
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

import config


def pick_evenly(total: int, n: int) -> list[int]:
    """0 ~ total-1 에서 같은 간격으로 n개를 고른다."""
    return np.linspace(0, total - 1, n).round().astype(int).tolist()


def parse_crohd_gt(text: str) -> dict[int, np.ndarray]:
    """CroHD gt.txt를 {프레임 번호: 머리 중심점 (N, 2)}로 바꾼다.

    8번째 열 3번은 동상이고 4번은 뜻을 확인하지 못해 뺀다.
    9번째 열이 0이면 완전히 가려진 머리라 뺀다.
    """
    rows = np.array([line.split(",") for line in text.split()], dtype=float)
    frames = np.unique(rows[:, 0]).astype(int)
    rows = rows[np.isin(rows[:, 7], (1, 2)) & (rows[:, 8] > 0)]
    centers = rows[:, 2:4] + rows[:, 4:6] / 2
    return {int(f): centers[rows[:, 0] == f] for f in frames}


def read_mall(n: int):
    """(id, 이미지 바이트, 머리 점)을 차례로 돌려준다."""
    with zipfile.ZipFile(config.MALL_ZIP) as z:
        gt = loadmat(io.BytesIO(z.read("mall_dataset/mall_gt.mat")))["frame"][0]
        for i in pick_evenly(len(gt), n):
            name = f"seq_{i + 1:06d}"
            yield f"mall_{name}", z.read(f"mall_dataset/frames/{name}.jpg"), gt[i]["loc"][0, 0]


def read_crohd(n: int):
    """정답이 있는 영상 4개에서 같은 수만큼 고른다."""
    with zipfile.ZipFile(config.CROHD_ZIP) as z:
        for video in ("HT21-01", "HT21-02", "HT21-03", "HT21-04"):
            base = f"HT21/train/{video}"
            gt = parse_crohd_gt(z.read(f"{base}/gt/gt.txt").decode())
            frames = sorted(gt)
            for i in pick_evenly(len(frames), n // 4):
                f = frames[i]
                yield f"{video}_{f:06d}", z.read(f"{base}/img1/{f:06d}.jpg"), gt[f]


def video_name(zip_name: str) -> str:
    """'VL_1.CCTV_3.중앙시장_9.Outdoor_보령중앙시장009(71)_json.zip' → 'jungang009'"""
    name = re.search(r"door_(.+?)\(\d+\)", zip_name)[1]
    return name.replace("서울망원시장", "mangwon").replace("보령중앙시장", "jungang").replace("EXCO", "exco")


def is_test_video(video: str, videos: list[str]) -> bool:
    """최종 시험용으로 떼어 둔 영상인지 확인한다. 비교와 미세조정에 쓰면 안 된다."""
    return sorted(videos).index(video) % config.AIHUB_TEST_EVERY == 0


def parse_aihub_points(label: dict) -> np.ndarray | None:
    """머리 점 (N, 2)를 돌려준다. 적힌 인원과 점 개수가 다르면 None."""
    crowd = label["image"]["crowdinfo"]
    points = np.array([o["directionindex"] for o in crowd["objects"]], dtype=float).reshape(-1, 2)
    return points if len(points) == crowd["counting"] else None


def pick_across_videos(by_video: dict[str, list], n: int) -> list:
    """영상마다 1장씩 돌아가며 n장을 고른다. 항상 같은 결과가 나온다."""
    rng = random.Random(0)
    pools = [rng.sample(items, len(items)) for _, items in sorted(by_video.items())]
    rng.shuffle(pools)
    picked = []
    while len(picked) < n and any(pools):
        picked += [pool.pop() for pool in pools if pool]
    return picked[:n]


def read_aihub():
    """검증용 CCTV에서 인원 단계마다 같은 수를 고른다."""
    zips = {p.name: p for p in config.AIHUB_DIR.rglob("V[SL]_*CCTV*.zip")}
    labels = {video_name(name): name for name in zips if name.startswith("VL_")}
    levels = [{} for _ in config.AIHUB_LEVELS]
    mismatched = 0
    for video, name in labels.items():
        if is_test_video(video, list(labels)):
            continue
        with zipfile.ZipFile(zips[name]) as z:
            for member in sorted(m for m in z.namelist() if m.endswith(".json")):
                points = parse_aihub_points(json.loads(z.read(member).decode("utf-8-sig")))
                if points is None:
                    mismatched += 1
                    continue
                for level, (low, high) in zip(levels, config.AIHUB_LEVELS):
                    if low <= len(points) <= high:
                        level.setdefault(video, []).append((video, name, member, points))
    print(f"aihub: 인원과 점 개수가 달라 제외한 정답 {mismatched}개")
    for level, (low, high) in zip(levels, config.AIHUB_LEVELS):
        picked = pick_across_videos(level, config.AIHUB_PER_LEVEL)
        print(f"aihub: {low}~{high}명 {len(picked)}장, 영상 {len({p[0] for p in picked})}개")
        for video, name, member, points in picked:
            image_zip = zips[name.replace("VL_", "VS_", 1).replace("_json.zip", ".zip")]
            with zipfile.ZipFile(image_zip) as z:
                jpg = z.read(member.replace(".json", ".jpg"))
            yield f"{video}_{Path(member).stem.split('_')[-1]}", jpg, points


READERS = {
    "mall": lambda: read_mall(config.SAMPLES_PER_DATASET),
    "crohd": lambda: read_crohd(config.SAMPLES_PER_DATASET),
    "aihub": read_aihub,
}


def save_samples(samples, out: Path) -> int:
    """이미지는 원본 그대로, 머리 점은 .npy로, 목록은 gt.json으로 저장한다."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "points").mkdir(exist_ok=True)
    items, ratios = [], [np.empty((0, 2))]
    for sample_id, jpg, points in samples:
        height, width = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[:2]
        (out / "images" / f"{sample_id}.jpg").write_bytes(jpg)
        np.save(out / "points" / f"{sample_id}.npy", points.astype(np.float32))
        items.append({"id": sample_id, "width": width, "height": height, "count": len(points)})
        ratios.append(points / (width, height))
    (out / "gt.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    ratio = np.concatenate(ratios)
    if len(ratio):   # 0~1을 고르게 채워야 정상. 벗어나면 좌표 기준이 다른 것
        low, high = ratio.min(axis=0), ratio.max(axis=0)
        print(f"머리 점 위치(화면 대비): 가로 {low[0]:.3f}~{high[0]:.3f}, 세로 {low[1]:.3f}~{high[1]:.3f}")
    return len(items)


if __name__ == "__main__":
    for dataset in sys.argv[1:]:
        count = save_samples(READERS[dataset](), config.EVAL_DIR / dataset)
        print(f"{dataset}: {count}장 저장 → {config.EVAL_DIR / dataset}")
