# 아키텍처

서비스 구성, DB, 요청 흐름, 모델 입력을 정리했습니다.

## 전체 구조

```mermaid
flowchart TB
    B["브라우저<br/>analyses.js · dashboard.js"]
    CAM["휴대폰 IP Webcam"]
    subgraph compose["compose.yaml — 서비스 5개"]
        D["django :8000<br/>Django + DRF"]
        R[("redis<br/>작업 대기열")]
        C["celery<br/>Worker"]
        F["fastapi :8001<br/>AI 추론 (GPU)"]
        P[("postgres")]
    end
    B -- "① 분석 요청 · 상태 조회" --> D
    D -- "② 작업 저장" --> P
    D -- "③ 작업 등록" --> R
    R -- "④ 작업 꺼냄" --> C
    CAM -- "8초 녹화" --> C
    C -- "⑤ 영상 → ⑥ 사람별 JSON" --> F
    C -- "⑦ 결과 저장" --> P
    CAM -. "실시간 보기 (Skeleton 화면은 django 를 거쳐 브라우저로)" .-> F
```

- PostgreSQL 은 **Django ORM 으로만** 씁니다. FastAPI 는 DB 를 모르고 영상을 받아 JSON 만 돌려줍니다.
- 공개 포트는 django `8000` 하나. fastapi `8001` 은 `127.0.0.1` 에만 열고, 브라우저는 로그인 확인을 거치는 Django 를 통해 실시간 화면을 받습니다.
- Django 와 Celery 는 같은 이미지(`backend/Dockerfile`)이고 명령만 다릅니다. 영상 파일은 DB 가 아니라 `media` 볼륨에 두고 둘이 함께 씁니다.

## DB (ERD)

```mermaid
erDiagram
    auth_user ||--o{ AnalysisJob : "요청한다"
    AnalysisJob ||--o{ PersonPrediction : "사람별 결과"
    auth_user {
        int id PK
        string username
        bool is_staff "대시보드·Admin"
    }
    AnalysisJob {
        bigint id PK
        int user_id FK
        string input_type "UPLOAD / IPWEBCAM"
        string video "Media 경로"
        string camera_name
        string source "8초 수집 / 장면 저장 / 자동 감지"
        string status "PENDING / STARTED / SUCCESS / FAILURE"
        text error_message
        float processing_seconds
        string title "사용자 수정 가능"
        text memo "사용자 수정 가능"
        datetime created_at
    }
    PersonPrediction {
        bigint id PK
        bigint job_id FK "CASCADE"
        int track_id "영상 안 사람 번호"
        string action_id "A001~A017"
        float confidence
        bool uncertain "< 0.30"
        json top3
        json windows "구간별 예측"
    }
    Camera {
        bigint id PK
        string name
        string url "관리자만, 내부망 IP"
        int rotation "0/90/180/270"
    }
```

| 테이블 | 저장하는 것 |
|---|---|
| `AnalysisJob` | 분석 요청 1건 — 누가, 어떤 입력으로, 지금 상태, 실패 사유, 처리 시간 |
| `PersonPrediction` | 그 영상 속 사람 1명의 예측. 두 사람이면 작업 1건에 2행 |
| `Camera` | 허용한 IP Webcam. 작업에는 이름만 남겨 카메라를 지워도 지난 기록이 남음 |

모델은 모두 `backend/analyses/models.py`. 영상 파일은 DB 밖(Media)에 두고 경로만 저장합니다. 일반 사용자는 제목·메모만 고칠 수 있습니다.

## 요청 흐름

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant JS as analyses.js
    participant V as views.py · jobs.py
    participant DB as PostgreSQL
    participant Q as Redis
    participant T as tasks.py · services.py
    participant F as FastAPI predictions.py

    U->>JS: [AI 분석 시작]
    JS->>V: POST /api/analyses/ (영상 또는 카메라 이름)
    V->>DB: AnalysisJob 저장 (PENDING)
    V-->>Q: commit 뒤 run_analysis 등록
    V-->>JS: 202 {id} — 바로 반환
    loop 2초마다
        JS->>V: GET /api/analyses/{id}/status/
    end
    Q->>T: Worker 가 꺼냄 → STARTED
    opt IP Webcam
        T->>T: camera_capture.py 8초 녹화
    end
    T->>F: POST /predict/video
    F->>F: Pose → 사람별 Feature → 모델
    F-->>T: 사람별 동작·Confidence JSON
    T->>DB: PersonPrediction 저장 + SUCCESS (실패면 FAILURE + 사유)
    JS->>V: GET /api/analyses/{id}/ → 결과 표 + 영상
```

| 단계 | 파일 |
|---|---|
| 화면·상태 조회·결과 표 | `backend/templates/analyses/index.html`, `backend/static/js/analyses.js` |
| 요청 접수·권한·작업 등록 | `backend/analyses/views.py`, `serializers.py`, `jobs.py` |
| 백그라운드 처리 | `backend/analyses/tasks.py`, `camera_capture.py`, `services.py` |
| 추론 API | `ai_service/routers/predictions.py` → `services/pose_pipeline.py` → `action_inference.py` |

함수 단위 입력·출력과 실패 처리는 [PIPELINE.md](PIPELINE.md).

## 모델 입력과 형식

분류 모델은 영상을 그대로 받지 못합니다. 숫자 2,646개를 받는 분류기라서, 영상에서 사람과 관절을 찾고 **학습 때와 같은 계산**으로 숫자를 만드는 단계가 앞에 있습니다.

```mermaid
flowchart LR
    A["영상<br/>최대 60초, 30fps 로"] --> B["YOLO11m-pose<br/>+ ByteTrack"]
    B --> C["사람마다 Frame 당 40개<br/>관절 34 · 각도 4 · 위치 2"]
    C --> D["8초 창 → 30단계<br/>(30 × 40)"]
    D --> E1["ExtraTrees 1000그루<br/>+ 변화량·요약 통계·움직임 요약 86 = 2,646"]
    D --> E2["1D-CNN 3개"]
    E1 --> G["확률 평균 → 동작 · Confidence"]
    E2 --> G
```

| 항목 | 내용 |
|---|---|
| 모델 파일 | `ai_service/models/action_model.joblib` (ExtraTrees), `action_cnn.pt` (1D-CNN), `feature_columns.json`, `training_info.json` |
| Pose | `yolo11m-pose.pt`, imgsz 640, 사람 conf 0.25, 관절 conf 0.5 |
| 학습 데이터 | 5명 × 17동작 × 정면·측면·뒤 = 255개 + 다른 구도 5개, 좌우 반전 · **현장식 증강**(바로 시작·중간부터·반복·오래 서 있기) · **카메라 각도 증강**(위·옆에서 본 것처럼) |
| 입력 영상 | mp4·mov·avi·mkv·webm, 100 MB 이하, 처음 60초까지 |
| IP Webcam | 관리자가 등록한 카메라만, 8초 수집 (또는 실시간 화면의 최근 8초 저장) |
| 응답 | `POST /predict/video` → `predictions: [{track_id, action_id, confidence, uncertain, top3, windows}]` |
| 속도 (RTX 3060) | 8초 영상 분석 약 4.3초 (Pose 가 4.1초), 실시간 보기 약 25fps. CPU 만 있으면 같은 이미지가 CPU 로 돌고 몇 배 느림 |
