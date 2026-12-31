"""results/ 의 예측을 채점해 표로 보여준다.

실행: python -m counting.score crohd
"""
import json
import sys

import numpy as np

import config


def grid_counts(output: str, array: np.ndarray, width: int, height: int) -> np.ndarray:
    """화면을 GRID x GRID로 나눠 칸마다 인원을 센다."""
    g = config.GRID
    if output == "points":
        x, y = array[:, 0] / width, array[:, 1] / height
        weight = np.ones(len(array))
    else:
        h, w = array.shape
        yy, xx = np.mgrid[:h, :w]
        x, y = (xx.ravel() + 0.5) / w, (yy.ravel() + 0.5) / h
        weight = array.ravel()
    col = np.clip((x * g).astype(int), 0, g - 1)
    row = np.clip((y * g).astype(int), 0, g - 1)
    return np.bincount(row * g + col, weights=weight, minlength=g * g)


def summarize(gt: np.ndarray, pred: np.ndarray, gt_grid: np.ndarray, pred_grid: np.ndarray, ms: np.ndarray) -> dict:
    error = pred - gt
    dense = gt >= config.DENSE_COUNT
    return {
        "MAE": np.abs(error).mean(),
        # 이미지를 다시 뽑아도 MAE가 이 범위 안에 있을 것으로 본다 (95%)
        "MAE 오차범위(±)": 1.96 * np.abs(error).std() / np.sqrt(len(error)),
        "RMSE": np.sqrt((error**2).mean()),
        "구역 오차": np.abs(pred_grid - gt_grid).sum(axis=1).mean(),
        # 음수면 밀집 장면에서 실제보다 적게 센 것
        "밀집 편향(%)": error[dense].sum() / gt[dense].sum() * 100 if dense.any() else None,
        "평균(ms)": ms.mean(),
        "p95(ms)": np.percentile(ms, 95),
    }


def score(model: str, dataset: str) -> dict:
    source, out = config.EVAL_DIR / dataset, config.RESULTS_DIR / model / dataset
    gt = json.loads((source / "gt.json").read_text(encoding="utf-8"))
    result = json.loads((out / "pred.json").read_text(encoding="utf-8"))
    pred = {item["id"]: item for item in result["items"]}
    if set(pred) != {item["id"] for item in gt}:
        raise ValueError(f"{model}: 예측한 이미지가 정답 목록과 다르다. 다시 실행해야 한다.")

    gt_grid, pred_grid = [], []
    for item in gt:
        size = item["width"], item["height"]
        gt_grid.append(grid_counts("points", np.load(source / "points" / f"{item['id']}.npy"), *size))
        pred_grid.append(grid_counts(result["output"], np.load(out / f"{item['id']}.npy"), *size))
    row = summarize(
        np.array([item["count"] for item in gt], dtype=float),
        np.array([pred[item["id"]]["count"] for item in gt]),
        np.array(gt_grid),
        np.array(pred_grid),
        np.array([pred[item["id"]]["ms"] for item in gt]),
    )
    return {"모델": model, **row, "GPU(MB)": result["gpu_mb"]}


def to_table(rows: list[dict]) -> str:
    def text(value) -> str:
        if value is None:
            return "-"
        return value if isinstance(value, str) else f"{value:.1f}"

    lines = [list(rows[0]), ["---"] * len(rows[0])] + [[text(v) for v in row.values()] for row in rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


if __name__ == "__main__":
    name = sys.argv[1]
    models = sorted(p.parent.parent.name for p in config.RESULTS_DIR.glob(f"*/{name}/pred.json"))
    print(to_table(sorted((score(m, name) for m in models), key=lambda row: row["MAE"])))
