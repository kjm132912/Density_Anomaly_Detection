"""미세조정용 데이터를 AI Hub 71368 CCTV에서 골라 저장한다.

실행: python -m counting.finetune_data

- data/finetune/aihub/{train,val}/ : 공식 학습 코드가 읽는 형식 (images/1.jpg, labels/1.npy)
- data/eval/aihub_val/, aihub_test/ : counting.runner로 채점할 원본 크기 이미지
"""
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import config
from counting.dataset import is_test_video, parse_aihub_points, pick_across_videos, save_samples, video_name


def split_videos(videos: list[str]) -> dict[str, list[str]]:
    """영상을 학습·검증·최종 시험용으로 나눈다. 같은 영상은 한 곳에만 들어간다."""
    videos = sorted(videos)
    test = [v for v in videos if is_test_video(v, videos)]
    rest = [v for v in videos if v not in test]
    val = rest[::config.FINETUNE_VAL_EVERY]
    return {"train": [v for v in rest if v not in val], "val": val, "test": test}


def pick_balanced(levels: list[dict[str, list]], n: int) -> list:
    """인원 단계마다 같은 수를 고른다. 밀집 장면부터 고르고, 모자란 만큼은 다음 단계에서 채운다."""
    picked = []
    for left in range(len(levels), 0, -1):
        picked += pick_across_videos(levels[left - 1], (n - len(picked)) // left)
    return picked


def read_split(videos: list[str], n: int):
    """고른 장면의 (id, 이미지 바이트, 머리 점)을 차례로 돌려준다."""
    zips = {p.name: p for p in config.AIHUB_DIR.rglob("V[SL]_*CCTV*.zip")}
    levels = [{} for _ in config.AIHUB_LEVELS]
    for name in sorted(zips):
        if not name.startswith("VL_") or video_name(name) not in videos:
            continue
        with zipfile.ZipFile(zips[name]) as z:
            for member in sorted(m for m in z.namelist() if m.endswith(".json")):
                points = parse_aihub_points(json.loads(z.read(member).decode("utf-8-sig")))
                if points is None:
                    continue
                for level, (low, high) in zip(levels, config.AIHUB_LEVELS):
                    if low <= len(points) <= high:
                        level.setdefault(video_name(name), []).append((name, member, points))
    for name, member, points in pick_balanced(levels, n):
        with zipfile.ZipFile(zips[name.replace("VL_", "VS_", 1).replace("_json.zip", ".zip")]) as z:
            jpg = z.read(member.replace(".json", ".jpg"))
        yield f"{video_name(name)}_{Path(member).stem.split('_')[-1]}", jpg, points


def shrink(image: np.ndarray, points: np.ndarray, long_side: int) -> tuple[np.ndarray, np.ndarray]:
    """긴 변이 long_side보다 크면 줄이고, 머리 점도 같은 비율로 옮긴다."""
    height, width = image.shape[:2]
    scale = min(1.0, long_side / max(height, width))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    new_height, new_width = image.shape[:2]
    points = points * (new_width / width, new_height / height)
    return image, points.clip(0, (new_width - 1, new_height - 1))


def save_training(samples, out: Path) -> list[dict]:
    """공식 학습 코드 형식으로 저장한다. 파일 이름이 숫자여야 해서 원래 이름은 list.json에 남긴다."""
    (out / "images").mkdir(parents=True)   # 이미 있으면 멈춘다. 만든 데이터를 덮어쓰지 않기 위함
    (out / "labels").mkdir()
    items = []
    for number, (sample_id, jpg, points) in enumerate(samples, 1):
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        image, points = shrink(image, points, config.FINETUNE_LONG_SIDE)
        jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        (out / "images" / f"{number}.jpg").write_bytes(jpg)
        np.save(out / "labels" / f"{number}.npy", points.astype(np.float32))
        items.append({"number": number, "id": sample_id, "count": len(points)})
    (out / "list.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    return items


def describe(split: str, items: list[dict]) -> str:
    """장수, 영상 수, 장소별·인원 단계별 장수를 한 줄로 적는다."""
    videos = [item["id"].split("_")[0] for item in items]
    places = Counter(video.rstrip("0123456789") for video in videos)
    levels = [sum(low <= item["count"] <= high for item in items) for low, high in config.AIHUB_LEVELS]
    return f"{split}: {len(items)}장, 영상 {len(set(videos))}개, 장소 {dict(sorted(places.items()))}, 인원 단계 {levels}"


def main() -> None:
    names = [p.name for p in config.AIHUB_DIR.rglob("VL_*CCTV*.zip")]
    for split, videos in split_videos([video_name(n) for n in names]).items():
        n = config.FINETUNE_SIZES[split]
        if split != "test":   # 최종 시험용은 학습 폴더에 두지 않는다
            print(describe(split, save_training(read_split(videos, n), config.FINETUNE_DIR / split)))
        if split != "train":
            out = config.EVAL_DIR / f"aihub_{split}"
            save_samples(read_split(videos, n), out)
            print(describe(out.name, json.loads((out / "gt.json").read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
