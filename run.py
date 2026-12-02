"""카메라 실행 스크립트.

python run.py                       # 웹캠
python run.py --source road.mp4     # 영상 파일로 테스트
python run.py --weights best.pt     # 파인튜닝 모델
python run.py --no-show --json      # 화면 없이 결과만 출력 (차량 탑재용)
python run.py --no-depth            # Orbbec 뎁스 끄고 크기 기반 거리 추정만 사용
q 키: 종료

뎁스: config.USE_DEPTH=True 이고 카메라 번호가 ORBBEC_COLOR_INDEX 일 때 Orbbec 뎁스로 거리 실측.
      장치가 없거나 뎁스가 안 나오면 자동으로 크기 기반 추정으로 대체 (상태 메시지는 stderr).
"""
import os
import sys

# VS Code 등에서 다른 파이썬으로 실행돼도 프로젝트 venv 파이썬으로 다시 실행
_HERE = os.path.dirname(os.path.abspath(__file__))
_VENV = os.path.join(_HERE, "venv")
_VENV_PY = os.path.join(_VENV, "bin", "python")


def _in_venv():
    # 경로 문자열 비교 금지: 한글 폴더명("c사용")은 디스크엔 NFD, VS Code가 넘기는 경로는 NFC라
    # 글자는 같아도 문자열이 달라짐 → 매번 "다르다"로 판정돼 execv 무한 반복(창 안 뜨고 CPU만 먹음)
    try:
        return os.path.samefile(sys.prefix, _VENV)
    except OSError:
        return False


if os.path.exists(_VENV_PY) and not _in_venv() and not os.environ.get("CAMERA_AI_REEXEC"):
    os.environ["CAMERA_AI_REEXEC"] = "1"  # 판정이 또 틀려도 재실행은 딱 한 번만
    os.execv(_VENV_PY, [_VENV_PY, "-u", os.path.abspath(__file__)] + sys.argv[1:])

import argparse
import json
import time

import cv2

import config as C
from perception import Perception, draw

DEPTH_GRACE_S = 3.0  # 유효한 뎁스가 이 시간 넘게 안 들어오면 원인 안내


def log(msg):
    # 상태 메시지는 stderr로 → --json 출력(stdout)에 섞이지 않게
    print(msg, file=sys.stderr, flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=C.CAMERA_SOURCE)
    ap.add_argument("--weights", default=C.WEIGHTS)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--json", action="store_true", help="프레임별 결과를 JSON으로 출력")
    ap.add_argument("--save", default=None, help="결과 영상 저장 경로 (예: out.mp4)")
    ap.add_argument("--no-depth", action="store_true", help="Orbbec 뎁스 사용 안 함")
    return ap.parse_args()


def open_depth(src, perception):
    """Orbbec 뎁스 시작. 조건이 안 맞거나 실패하면 None → 크기 기반 거리 추정."""
    if not C.USE_DEPTH or src != C.ORBBEC_COLOR_INDEX:
        return None
    try:
        from orbbec_depth import OrbbecDepth
        cam = OrbbecDepth()
    except Exception as e:  # 장치 없음 / SDK 로드 실패 등
        log(f"[Depth] Orbbec 뎁스 시작 실패 → 크기 기반 거리 추정 사용 ({e})")
        return None
    w, h, fps = cam.profile
    log(f"[Depth] Orbbec 뎁스 {w}x{h}@{fps}fps, 하드웨어 정렬={'ON' if cam.hw_aligned else 'OFF'}")
    if not cam.hw_aligned:
        log("[Depth] 경고: 하드웨어 정렬(D2C) 미지원 → 뎁스와 컬러 시점이 어긋나 거리 오차가 생길 수 있음")
    if cam.color_intrinsic:  # 공장 캘리브레이션 초점거리 → 크기 기반 추정도 더 정확해짐
        fx, _, _, _, iw, _ = cam.color_intrinsic
        perception.set_color_intrinsic(fx, iw)
    return cam


def depth_warning(cam) -> str:
    if cam.ldp_triggered():
        return ("[Depth] 뎁스 값이 전부 0: 레이저 근접 보호(LDP)가 작동해서 IR 레이저가 꺼져 있음\n"
                "        → 센서 앞면 보호필름/가림막, 렌즈 바로 앞 물체를 치우고 다시 실행. 지금은 크기 기반 추정 사용")
    return (f"[Depth] 뎁스 값이 {DEPTH_GRACE_S:.0f}초 넘게 0 → 크기 기반 추정 사용 "
            f"(측정 범위 {C.DEPTH_MIN_MM / 1000}~{C.DEPTH_MAX_MM / 1000}m 밖이거나 센서가 가려짐)")


def main():
    args = parse_args()
    src = int(args.source) if str(args.source).isdigit() else args.source

    cap = cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_HEIGHT)
    if not cap.isOpened():
        msg = f"카메라/영상 열기 실패: {args.source}"
        if isinstance(src, int):
            msg += ("\n→ macOS 카메라 권한 확인: 시스템 환경설정 > 보안 및 개인정보 보호 > 카메라 에서"
                    "\n  'Visual Studio Code'(또는 터미널) 체크 후 VS Code를 완전히 종료(Cmd+Q)했다가 다시 실행")
        raise SystemExit(msg)

    weights = args.weights
    if not os.path.isabs(weights) and os.path.exists(os.path.join(_HERE, weights)):
        weights = os.path.join(_HERE, weights)  # 어디서 실행해도 모델 파일 찾도록
    perception = Perception(weights)
    writer = None
    depth_cam = None if args.no_depth else open_depth(src, perception)
    depth_ok_t = time.time()  # 마지막으로 유효한 뎁스를 받은 시각
    depth_warned = False
    aspect_checked = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            depth = None
            if depth_cam is not None:
                if not aspect_checked:
                    aspect_checked = True
                    dw, dh, _ = depth_cam.profile
                    fh, fw = frame.shape[:2]
                    if abs(fw / fh - dw / dh) > 0.01:
                        log(f"[Depth] 경고: 컬러 {fw}x{fh}와 뎁스 {dw}x{dh}의 비율이 달라 거리 측정 위치가 어긋남"
                            " → config.py FRAME_WIDTH/HEIGHT를 16:9로 맞출 것")
                d = depth_cam.latest()
                if d is not None and d.any():  # 전부 0이면 레이저 꺼짐/가림 → 뎁스 없는 것으로 처리
                    depth, depth_ok_t, depth_warned = d, time.time(), False
                elif not depth_warned and time.time() - depth_ok_t > DEPTH_GRACE_S:
                    depth_warned = True
                    log(depth_warning(depth_cam))

            result = perception.process(frame, depth)

            # ---- 판단/제어 파트로 넘길 지점 ----
            # 예) socket / ROS publish / 시리얼 통신 등으로 result.to_dict() 전송
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False))

            if args.save or not args.no_show:
                vis = draw(frame, result)
                if args.save:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fps = cap.get(cv2.CAP_PROP_FPS) or 30
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    writer.write(vis)
                if not args.no_show:
                    cv2.imshow("camera_ai", vis)
                    key = cv2.waitKey(1)
                    # q / Q / ESC / 한글 입력 상태의 'ㅂ' 모두 종료
                    if key != -1 and (key & 0xFF in (ord("q"), ord("Q"), 27) or key == 0x3142):
                        break
                    # 창의 빨간 닫기(X) 버튼을 눌러도 종료
                    if cv2.getWindowProperty("camera_ai", cv2.WND_PROP_VISIBLE) < 1:
                        break
    finally:
        if depth_cam is not None:
            depth_cam.close()
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
