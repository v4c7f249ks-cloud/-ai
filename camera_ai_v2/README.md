# `camera_ai_v2` (안정화·다중 검수 버전)

기존 루트 원본 코드를 보존한 상태에서, 오케스트레이션 다중 교차 검수 결과를 반영한 개선 버전입니다.

## 실행 방법

저장소 루트의 `venv/`, `yolo11n.pt`, `orbbec_sdk/libOrbbecSDK.1.10.dylib`를 자동으로 참조하므로 별도 복사 없이 바로 실행할 수 있습니다.

```bash
python camera_ai_v2/run.py                       # 웹캠 / Orbbec 카메라
python camera_ai_v2/run.py --source road.mp4     # 영상 파일 테스트
python camera_ai_v2/run.py --no-show --json      # 차량 탑재용 JSON 출력
python camera_ai_v2/run.py --save out.mp4        # 결과 영상 + out.timestamps.csv 저장
```

## 주요 개선 사항

- **`--json` stdout 완전 격리 및 즉시 flush:** `ultralytics` / `Perception` 로그가 JSON 스트림을 오염시키지 않도록 fd 수준 격리 및 줄 단위 flush 적용
- **실시간 소스 끊김 복구 및 Watchdog:** 라이브 카메라/RTSP 단선 시 백오프 재연결 + `status` JSON 발행, 첫 프레임 및 실행 중 read hang 감지(`exit 3`)
- **시그널 안전 종료:** `SIGINT`/`SIGTERM` 수신 시 MP4 `moov` 헤더와 Orbbec 파이프라인을 안전하게 정리하고 종료(`exit 0`)
- **Fail-Safe 거리/뎁스 판정:** 정면 거리 미측정·`NaN` 시 `"unknown"` 등급 반환, 유효 픽셀 수(`DEPTH_MIN_VALID_PX`) 및 실제 `d.shape` 비율 검증, 수직 초점거리(`fy`) 보정
- **Orbbec SDK 스레드 종료 안전성:** `close()` 시 락 해제 후 `join` 및 미종료 시 세그폴트(Use-After-Free) 방지
- **GUI/CLI 안정화:** `cv2.waitKeyEx(1)` 적용(한글 `ㅑ`/방향키 오종료 제거), `--save` 타임스탬프 사이드카(`.timestamps.csv`) 저장
