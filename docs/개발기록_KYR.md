# 개발기록

## 2026-12-31 DM-Count 가중치 읽기 오류 수정
- **맥락/문제:** GPU 서버에서 `counting.run_dmcount`를 실행하면 `torch.load`에서 `UnpicklingError`로 멈췄다. `model_qnrf.pth`가 PyTorch 1.6 이전 저장 형식인데, PyTorch 2.6부터 `weights_only=True`가 기본값이 됐다.
- **대안:** ① `weights_only=False`로 읽기 ② PyTorch를 2.6보다 낮은 버전으로 설치
- **선택과 근거:** ①. 한 줄만 바꾸면 된다. 파일 안의 코드가 실행될 수 있으므로 공식 저장소에 적힌 링크에서 받은 파일만 쓴다.
- **효과:** 서버에서 CroHD 100장, AI Hub 300장을 모두 실행하고 채점했다.

(작성: KYR)
