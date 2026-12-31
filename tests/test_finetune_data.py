import json
import zipfile

import cv2
import numpy as np
import pytest

import config
from counting.finetune_data import main, pick_balanced, shrink, split_videos


def test_영상은_한_곳에만_들어간다():
    videos = [f"v{i:03d}" for i in range(191)]
    split = split_videos(videos)
    assert [len(split[k]) for k in ("train", "val", "test")] == [121, 31, 39]
    assert sorted(sum(split.values(), [])) == videos


def test_밀집_장면이_모자라면_다른_단계에서_채운다():
    levels = [{"a": list(range(100))}, {"a": list(range(100, 200))}, {"a": [200, 201]}]
    picked = pick_balanced(levels, 32)
    assert len(set(picked)) == 32
    assert [sum(low <= p < low + 100 for p in picked) for low in (0, 100, 200)] == [15, 15, 2]


def test_이미지를_줄이면_머리_점도_옮긴다():
    image, points = shrink(np.zeros((1080, 1920, 3), np.uint8), np.array([[960.0, 540.0], [1925.0, -3.0]]), 1280)
    assert image.shape == (720, 1280, 3)
    assert points.tolist() == [[640, 360], [1279, 0]]   # 화면 밖 점은 가장자리로
    assert shrink(np.zeros((10, 20, 3), np.uint8), np.empty((0, 2)), 1280)[1].shape == (0, 2)


def test_학습_코드_형식으로_저장한다(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AIHUB_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(config, "FINETUNE_DIR", tmp_path / "finetune")
    monkeypatch.setattr(config, "FINETUNE_SIZES", {"train": 9, "val": 3, "test": 3})
    (tmp_path / "raw").mkdir()
    for i in range(1, 11):
        base = f"1.CCTV_3.중앙시장_{i}.Outdoor_보령중앙시장{i:03d}(3)"
        with (zipfile.ZipFile(tmp_path / f"raw/VL_{base}_json.zip", "w") as labels,
              zipfile.ZipFile(tmp_path / f"raw/VS_{base}.zip", "w") as images):
            for frame, count in enumerate((0, 20, 60)):
                # 밝기로 영상을, 인원으로 장면을 구분한다
                jpg = cv2.imencode(".jpg", np.full((1080, 1920, 3), i * 20, np.uint8))[1].tobytes()
                crowd = {"counting": count, "objects": [{"directionindex": [960, 540]}] * count}
                stem = f"/Outdoor_보령중앙시장{i:03d}_{frame:03d}"
                labels.writestr(f"{stem}.json", json.dumps({"image": {"crowdinfo": crowd}}))
                images.writestr(f"{stem}.jpg", jpg)
    main()
    seen = {}
    for split, n in (("train", 9), ("val", 3)):
        items = json.loads((tmp_path / f"finetune/{split}/list.json").read_text(encoding="utf-8"))
        assert [item["number"] for item in items] == list(range(1, n + 1))
        for item in items:   # 이미지와 정답의 짝이 맞는지
            jpg = (tmp_path / f"finetune/{split}/images/{item['number']}.jpg").read_bytes()
            image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            points = np.load(tmp_path / f"finetune/{split}/labels/{item['number']}.npy")
            assert image.shape == (720, 1280, 3)
            assert abs(image.mean() - int(item["id"][7:10]) * 20) < 2
            assert points.shape == (item["count"], 2) and (points == (640, 360)).all()
        seen[split] = {item["id"] for item in items}
    for split in ("val", "test"):
        gt = json.loads((tmp_path / f"eval/aihub_{split}/gt.json").read_text(encoding="utf-8"))
        assert (gt[0]["width"], len(gt)) == (1920, 3)
        seen[f"eval_{split}"] = {item["id"] for item in gt}
    assert seen["val"] == seen["eval_val"]
    videos = [{i.split("_")[0] for i in seen[k]} for k in ("train", "val", "eval_test")]
    assert not (videos[0] & videos[1] or videos[0] & videos[2] or videos[1] & videos[2])
    assert not (tmp_path / "finetune/test").exists()
    with pytest.raises(FileExistsError):   # 다시 돌려도 덮어쓰지 않는다
        main()
