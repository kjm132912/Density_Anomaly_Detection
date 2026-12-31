"""모든 모델을 같은 방식으로 실행하고 시간을 잰다.

모델 담당자는 predict 함수만 만들면 된다.

    from counting.runner import run

    def predict(image):          # 원본 크기 BGR 이미지 (높이, 너비, 3)
        ...                      # 전처리 + 추론 + 후처리
        return points            # numpy 배열

    run("P2PNet", "crohd", "points", predict)

output 종류
- "points":  머리 점 (N, 2). 원본 이미지 픽셀 좌표 (x, y)
- "density": 밀도 지도 (h, w). 이미지 전체를 덮고, 모두 더하면 인원수. 크기는 원본보다 작아도 된다.
"""
import json
import sys
import time
from typing import Callable

import cv2
import numpy as np

import config


def count_people(output: str, array: np.ndarray) -> float:
    return float(len(array)) if output == "points" else float(array.sum())


def run(model: str, dataset: str, output: str, predict: Callable[[np.ndarray], np.ndarray]) -> None:
    """예측을 results/<모델>/<데이터셋>/ 에 저장한다."""
    if output not in ("points", "density"):
        raise ValueError(f"output은 points 또는 density여야 한다: {output}")
    source = config.EVAL_DIR / dataset
    out = config.RESULTS_DIR / model / dataset
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((source / "gt.json").read_text(encoding="utf-8"))

    first = cv2.imread(str(source / "images" / f"{gt[0]['id']}.jpg"))
    for _ in range(config.WARMUP):
        predict(first)

    torch = sys.modules.get("torch")   # PyTorch를 쓰는 모델일 때만 GPU 메모리를 잰다
    use_gpu = torch is not None and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()

    items = []
    for item in gt:
        image = cv2.imread(str(source / "images" / f"{item['id']}.jpg"))
        start = time.perf_counter()
        array = predict(image)   # numpy로 돌려받으므로 GPU 계산이 끝난 시점까지 측정된다
        ms = (time.perf_counter() - start) * 1000
        expected = array.ndim == 2 and (output == "density" or array.shape[1] == 2)
        if not expected:
            raise ValueError(f"{output} 출력 모양이 잘못됐다: {array.shape}")
        np.save(out / f"{item['id']}.npy", array.astype(np.float32))
        items.append({"id": item["id"], "count": count_people(output, array), "ms": ms})

    gpu_mb = torch.cuda.max_memory_allocated() / 1024**2 if use_gpu else None
    result = {"model": model, "dataset": dataset, "output": output, "gpu_mb": gpu_mb, "items": items}
    (out / "pred.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{model} / {dataset}: {len(items)}장 완료 → {out}")
