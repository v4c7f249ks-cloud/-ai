"""카메라 AI 설정값. 파인튜닝 후에는 WEIGHTS 경로만 바꾸면 됨."""

# ---- 모델 ----
WEIGHTS = "yolo11n.pt"      # 파인튜닝 후: "runs/detect/train/weights/best.pt"
IMG_SIZE = 640
CONF_THRES = 0.35
IOU_THRES = 0.5
DEVICE = None               # None이면 자동 (cuda > mps > cpu)
TRACKER = "bytetrack.yaml"  # 객체 ID 추적
ALLOW_WEIGHTS_DOWNLOAD = False  # 로컬에 가중치가 없을 때 ultralytics 자동 다운로드 허용 여부

# ---- 카메라 ----
CAMERA_SOURCE = 1           # 1 = Orbbec Gemini E (컬러), 0 = 맥북 내장 카메라, 또는 "video.mp4", "rtsp://..."
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAMERA_HFOV_DEG = 70.0      # 카메라 수평 화각 (캘리브레이션 전 대략값)
FOCAL_PX = None             # 캘리브레이션으로 구한 초점거리(px). 있으면 HFOV 대신 사용

# ---- 뎁스 (Orbbec Gemini E, orbbec_depth.py) ----
USE_DEPTH = True            # 뎁스 센서로 실제 거리 측정. Orbbec 없거나 실패하면 자동으로 크기 기반 추정
ORBBEC_COLOR_INDEX = 1      # Orbbec 컬러가 잡히는 카메라 번호. CAMERA_SOURCE가 이 값일 때만 뎁스 사용
                            # (뎁스는 컬러 시점에 정렬된 640x360(16:9) → FRAME도 16:9 유지할 것)
DEPTH_ROI = 0.5             # 박스 중앙의 이 비율 영역만 사용 (가장자리 배경 제외)
DEPTH_PERCENTILE = 30       # 그 영역 뎁스값 중 하위 몇 % 지점을 거리로 (뒤쪽 배경 섞임 방지)
DEPTH_MIN_MM = 150          # 유효 뎁스 범위 (이 밖의 값은 무시)
DEPTH_MAX_MM = 10000
DEPTH_MAX_AGE_S = 0.1       # 이보다 오래된 뎁스는 stale (30fps 기준 약 3프레임. 잦으면 0.2로)
DEPTH_MIN_VALID_PX = 100    # 유효 범위 픽셀 수가 이보다 적으면 '뎁스 없음'
DEPTH_ASPECT_TOL = 0.01     # 컬러/뎁스 가로세로 비율 상대 오차 허용치

# ---- 실시간 소스 끊김 처리 (카메라/rtsp 등) ----
CAPTURE_BUFFER_SIZE = 1     # 오래된 프레임이 쌓이지 않게
NET_TIMEOUT_MS = 5000       # rtsp/http: FFMPEG 열기/읽기 타임아웃
LIVE_REREAD_TRIES = 2       # 다시 열기 전에 기존 cap으로 재시도할 횟수
LIVE_RETRY_BASE_S = 0.25    # 재연결 간격 시작값 (실패마다 2배)
LIVE_RETRY_MAX_DELAY_S = 2.0
LIVE_LOST_TIMEOUT_S = 10.0  # 이 시간 안에 복구되지 않으면 exit 3
STATUS_HEARTBEAT_S = 1.0    # 끊김 중 status 줄 출력 주기
LIVE_STALL_EXIT_S = 15.0    # read/open이 이 시간 넘게 블록되면 강제 종료(exit 3). None이면 끔. NET_TIMEOUT_MS보다 커야 함
LIVE_FIRST_FRAME_TIMEOUT_S = 20.0  # 시작 직후 첫 프레임 수신 전 read 블록 강제 종료(exit 3). None이면 끔

# ---- 관심 클래스 (COCO 기준 이름) ----
# 파인튜닝해서 클래스 바뀌면 여기도 수정. 빈 리스트면 전부 사용
TARGET_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "traffic light", "stop sign",
]

# 거리 추정용 실제 물체 높이 (m)
REAL_HEIGHT_M = {
    "person": 1.7, "bicycle": 1.1, "car": 1.5, "motorcycle": 1.2,
    "bus": 3.2, "truck": 3.0, "traffic light": 0.9, "stop sign": 0.75,
}

# ---- 위험 판단 ----
# 화면 가로 기준 내 차선(정면) 영역 비율 (0~1)
EGO_LANE_X = (0.35, 0.65)
DANGER_DIST_M = 8.0         # 정면 영역 안에서 이 거리보다 가까우면 위험
WARN_DIST_M = 15.0
UNKNOWN_FRONT_LEVEL = "unknown"  # 정면 객체의 거리를 모를 때 레벨: "unknown" | "warn" | "danger"

# ---- 저장 ----
VIDEO_FPS_FALLBACK = 30.0   # CAP_PROP_FPS가 비정상(nan/0/inf 등)일 때
VIDEO_FPS_RANGE = (1.0, 120.0)
SAVE_TIMESTAMPS = True      # --save 사용 시 프레임별 실제 시각을 <파일명>.timestamps.csv로 함께 저장
