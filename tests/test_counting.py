import json
import zipfile

import cv2
import numpy as np
import pytest

import config
from counting.dataset import (is_test_video, parse_aihub_points, parse_crohd_gt, pick_across_videos, pick_evenly,
                              read_aihub, save_samples, video_name)
from counting.run_yolo26n import top_centers
from counting.runner import run
from counting.score import grid_counts, score, summarize, to_table


@pytest.fixture
def eval_set(tmp_path, monkeypatch):
    """100x80 이미지 2장. 정답은 각각 2명, 0명."""
    monkeypatch.setattr(config, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    jpg = cv2.imencode(".jpg", np.zeros((80, 100, 3), np.uint8))[1].tobytes()
    points = np.array([[10.0, 10.0], [90.0, 70.0]])
    save_samples([("a", jpg, points), ("b", jpg, np.empty((0, 2)))], tmp_path / "eval/toy")
    return points


def test_같은_간격으로_고르고_겹치지_않는다():
    assert pick_evenly(429, 25)[0] == 0 and pick_evenly(429, 25)[-1] == 428
    assert len(set(pick_evenly(429, 25))) == 25


def test_crohd는_보이는_사람만_센다():
    text = "\n".join([
        "1,1,10,20,4,6,1,1,1.0",   # 사람
        "1,2,30,40,4,6,1,2,0.5",   # 서 있는 사람
        "1,3,50,60,4,6,1,3,1.0",   # 동상
        "1,4,50,60,4,6,1,1,0.0",   # 완전히 가려진 머리
        "2,4,50,60,4,6,1,1,0.0",   # 보이는 사람이 없는 프레임
    ])
    gt = parse_crohd_gt(text)
    assert gt[1].tolist() == [[12, 23], [32, 43]]
    assert gt[2].shape == (0, 2)


def test_점과_밀도지도의_구역_계산이_같다():
    points = np.array([[10.0, 10.0], [90.0, 70.0], [100.0, 80.0]])   # 마지막 점은 화면 끝
    density = np.zeros((8, 10))
    density[1, 1], density[7, 9] = 1, 2
    from_points = grid_counts("points", points, 100, 80)
    assert from_points[0] == 1 and from_points[-1] == 2
    assert np.array_equal(from_points, grid_counts("density", density, 100, 80))


def test_지표_계산():
    row = summarize(np.array([100.0, 10.0]), np.array([90.0, 14.0]),
                    np.array([[100.0, 0], [10, 0]]), np.array([[80.0, 10], [14, 0]]), np.array([10.0, 20.0]))
    assert row["MAE"] == 7
    assert row["RMSE"] == pytest.approx(58**0.5)
    assert row["구역 오차"] == 17
    assert row["밀집 편향(%)"] == -10
    assert row["평균(ms)"] == 15


def test_정답을_그대로_내면_오차가_0이다(eval_set):
    answers = iter([eval_set] * (config.WARMUP + 1) + [np.empty((0, 2))])
    run("정답", "toy", "points", lambda image: next(answers))
    row = score("정답", "toy")
    assert row["MAE"] == 0 and row["구역 오차"] == 0
    assert "| 정답 | 0.0 |" in to_table([row])


def test_밀도지도_모델도_채점된다(eval_set):
    run("밀도", "toy", "density", lambda image: np.full((8, 10), 1 / 80))   # 항상 1명
    assert score("밀도", "toy")["MAE"] == pytest.approx(1, abs=1e-4)


def test_출력_모양이_틀리면_멈춘다(eval_set):
    with pytest.raises(ValueError):
        run("오류", "toy", "points", lambda image: np.zeros((3, 4)))


def aihub_label(count: int, points: int) -> dict:
    return {"image": {"crowdinfo": {"counting": count, "objects": [{"directionindex": [5.0, 6.0]}] * points}}}


def test_aihub_점_개수가_인원과_다르면_버린다():
    assert parse_aihub_points(aihub_label(2, 2)).shape == (2, 2)
    assert parse_aihub_points(aihub_label(0, 0)).shape == (0, 2)
    assert parse_aihub_points(aihub_label(3, 2)) is None


def test_영상마다_돌아가며_고른다():
    by_video = {"a": list(range(50)), "b": [100, 101], "c": [200]}
    picked = pick_across_videos(by_video, 5)
    assert {100, 101, 200} < set(picked) and len(set(picked)) == 5
    assert picked == pick_across_videos(by_video, 5)
    assert len(pick_across_videos(by_video, 999)) == 53


def test_aihub는_시험용_영상을_빼고_고른다(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AIHUB_DIR", tmp_path)
    monkeypatch.setattr(config, "AIHUB_PER_LEVEL", 4)
    for i in range(1, 11):
        base = f"1.CCTV_3.중앙시장_{i}.Outdoor_보령중앙시장{i:03d}(3)"
        with (zipfile.ZipFile(tmp_path / f"VL_{base}_json.zip", "w") as labels,
              zipfile.ZipFile(tmp_path / f"VS_{base}.zip", "w") as images):
            for frame, count in enumerate((5, 20, 60)):
                stem = f"/Outdoor_보령중앙시장{i:03d}_{frame:03d}"
                labels.writestr(f"{stem}.json", json.dumps(aihub_label(count, count)))
                images.writestr(f"{stem}.jpg", f"{i}-{frame}")
    samples = list(read_aihub())
    assert [len(points) for _, _, points in samples] == [5] * 4 + [20] * 4 + [60] * 4
    videos = {sample_id.split("_")[0] for sample_id, _, _ in samples}
    assert videos.isdisjoint({"jungang001", "jungang006"})   # 5개 중 1개는 최종 시험용
    for sample_id, jpg, _ in samples:   # 이미지와 정답의 짝이 맞는지
        video, frame = sample_id.removeprefix("jungang").split("_")
        assert jpg.decode() == f"{int(video)}-{int(frame)}"


def test_영상_이름을_영문으로_바꾼다():
    assert video_name("VL_1.CCTV_1.EXCO_64.Indoor_EXCO064(59)_json.zip") == "exco064"
    assert video_name("VL_1.CCTV_2.망원시장_1.Outdoor_서울망원시장001(60)_json.zip") == "mangwon001"
    videos = [f"v{i}" for i in range(10)]
    assert [v for v in videos if is_test_video(v, videos)] == ["v0", "v5"]


def test_전신_상자는_위쪽_가운데를_점으로_쓴다():
    boxes = np.array([[10.0, 20.0, 30.0, 80.0]])
    assert top_centers(boxes).tolist() == [[20, 20]]
    assert top_centers(np.empty((0, 4))).shape == (0, 2)
