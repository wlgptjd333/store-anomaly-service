# 무인 상점 이상행동 감지

[![check](https://github.com/wlgptjd333/store-anomaly-service/actions/workflows/ci.yml/badge.svg)](https://github.com/wlgptjd333/store-anomaly-service/actions/workflows/ci.yml)

카메라 영상에서 사람마다 자세를 추적해 **이상행동 17가지**를 구분하고, 기록과 통계로 남기는 웹 서비스입니다.
데이터 정리와 모델 학습([`training/`](training/)), 추론 서버, 웹 서비스가 이 저장소에 모두 있습니다.

`YOLO11 Pose` `PyTorch` `scikit-learn` `Django` `FastAPI` `Celery` `PostgreSQL` `Docker`

| 처음 보는 사람 (Test) | 현장처럼 바꾼 영상 | 8초 영상 분석 | 실시간 보기 |
|:---:|:---:|:---:|:---:|
| **90.2%** | **88.2%**<br/><sub>개선 전 73.7%</sub> | **4.3초**<br/><sub>RTX 3060</sub> | **25 fps**<br/><sub>RTX 3060</sub> |

![분석 결과 화면](docs/images/screen_result_success.png)

## 하는 일

- **영상 업로드** 또는 **IP Webcam**(휴대폰 카메라)으로 분석을 요청하면 작업 번호를 바로 돌려주고, 처리는 뒤에서 합니다.
- 사람마다 가장 가까운 동작과 확신도를 저장합니다. 30% 미만은 `판단 불확실`로 표시합니다.
- **실시간 보기**는 카메라 화면에 뼈대와 예측을 겹쳐 보여 주고, 같은 동작이 이어지면 장면을 자동으로 저장합니다.
- 관리자 대시보드에서 기간 · 동작 · 상태별 통계를 보고 CSV로 내려받습니다.

| 분류 | 동작 |
|---|---|
| 기물 파손 | 키오스크 두드리기 · 한손 물건 던지기 · 앞차기 · 잡고 흔들기 · 샷건 |
| 폭력 | 밀치기 · 휘두르기 · 몸통 박치기 |
| 장시간 머묾 | 바닥에 앉기 · 위에 앉기 · 앞으로 눕기 · 뒤로 눕기 |
| 도난 의심 | 쪼그려 물건 빼내기 |
| 응급 | 구토 · 옆으로 쓰러지기 · 뒤로 넘어지기 · 앞으로 넘어지기 |

## 구조

```mermaid
flowchart LR
    U["브라우저 · IP Webcam"] --> D["Django + DRF<br/>접수 · 권한 · 대시보드"]
    D --> Q[("Redis")]
    Q --> C["Celery Worker"]
    C --> F["FastAPI (GPU)<br/>YOLO11m Pose → 특징 → 분류"]
    C --> P[("PostgreSQL")]
    D --- P
```

- 추론 서버는 DB를 모릅니다. 영상을 받아 JSON만 돌려주므로 모델을 바꿔도 웹 서비스는 그대로입니다.
- 특징 계산 코드는 학습과 서비스가 `training/src`를 함께 씁니다. 학습 때와 다른 계산이 들어갈 틈이 없습니다.
- 밖으로 여는 포트는 Django 하나입니다. 카메라는 관리자가 등록한 내부망 주소만 허용해 SSRF를 막습니다.

ERD와 요청 흐름은 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), 함수 단위 흐름은 [docs/PIPELINE.md](docs/PIPELINE.md)에 있습니다.

## 모델

```mermaid
flowchart LR
    V["영상"] --> P["YOLO11m Pose<br/>+ ByteTrack"] --> F["몸 크기 정규화<br/>프레임당 40개 값"] --> S["8초 창<br/>30단계 시퀀스"]
    S --> E["ExtraTrees"] --> A["확률 평균"]
    S --> N["1D-CNN × 3"] --> A
```

5명 × 17동작 × 3방향(정면 · 측면 · 뒤) 영상 255개로 학습했습니다.
모델은 사람 단위 4-fold(S01~S04)로 고르고, 다른 날 촬영한 S05는 마지막 확인에만 썼습니다.

| 버전 | 4-fold | 현장처럼 바꾼 영상 | Test S05 |
|---|:---:|:---:|:---:|
| ExtraTrees + 1D-CNN (YOLO11n Pose) | 89.7% | 73.7% | 88.2% |
| + YOLO11m Pose, 현장식 증강 | 90.0% | 87.6% | 90.2% |
| **+ 카메라 각도 증강, 움직임 요약 특징** | **91.8%** | **88.2%** | **90.2%** |

![현장처럼 바꾼 영상에서의 정확도](training/docs/images/field_robust.png)

선택의 이유와 버린 대안은 [기술 결정 기록](training/docs/DESIGN_DECISIONS.md)에 숫자와 함께 남겼습니다.

## 실제로 부딪힌 문제

**현장 영상에서 정확도가 떨어졌다.**
학습 영상은 "서 있기 → 동작 한 번 → 서 있기"인데, 현장에서는 걸어 들어와 바로 동작하거나 반복합니다. 평가 영상을 그렇게 바꿔 보니 67~82%까지 떨어졌습니다. 학습에 같은 변형을 무작위로 넣어 73.7%를 87.6%로 올렸습니다.

**서버에서만 추론이 2배 느렸다.**
같은 코드가 스크립트로는 29 fps, 서버에서는 14 fps였습니다. 모델을 불러온 요청 스레드가 살아 있는 동안 추론이 느려지는 것이 원인이었고, 처리 스레드 안에서 불러오게 바꿔 30 fps로 돌아왔습니다(YOLO11n, CPU 기준).

**실시간으로는 맞는데 저장 분석은 "눕기"로 나왔다.**
휴대폰을 세로로 들어 영상이 90° 누워 저장된 것이 원인이었습니다. 카메라별 회전 설정을 두고, 실시간 화면의 최근 8초를 그대로 저장하게 했습니다.

나머지 기록은 [docs/TESTING.md](docs/TESTING.md)에 있습니다.

## 실행

Docker Desktop(Compose v2)이 필요합니다. NVIDIA GPU가 없어도 동작하지만 느립니다.

```bash
git clone https://github.com/wlgptjd333/store-anomaly-service.git
cd store-anomaly-service
cp .env.example .env
```

`.env`에서 `DJANGO_SECRET_KEY`와 `POSTGRES_PASSWORD`를 긴 무작위 문자열로 바꿉니다. GPU가 없으면 `COMPOSE_FILE` 줄을 지웁니다.

```bash
docker compose up -d --build
docker compose exec django python manage.py createsuperuser
```

| 화면 | 주소 |
|---|---|
| 서비스 | http://localhost:8000/ |
| 관리자 대시보드 | http://localhost:8000/dashboard/ |
| 추론 API 문서 (로컬 전용) | http://localhost:8001/docs |

분류 모델은 `ai_service/models/`에 들어 있고, Pose 가중치는 이미지를 빌드할 때 받습니다.

## 테스트

```bash
bash scripts/check.sh   # 린트 · Django check · migration · 단위 테스트 44개
```

push마다 GitHub Actions가 같은 확인을 돌립니다. 실제 서버를 거친 기능 시험은 [docs/TESTING.md](docs/TESTING.md)에 있습니다.

## 한계

- 학습 데이터가 5명, 한 장소입니다. 다른 사람 · 장소 · 카메라 높이에서는 정확도가 떨어질 수 있습니다. 높은 곳에서 대각선으로 찍은 새 영상 5개는 처음에 2개만 맞혔습니다.
- 17개 중 하나를 고르는 구조라 "정상 행동"을 따로 판정하지 못합니다.
- Test는 1명, 영상 51개입니다. 한 개가 약 2%p입니다.

## 저장소 안내

```text
backend/      Django · DRF · Celery · 화면
ai_service/   FastAPI 추론 서버와 모델
training/     데이터 정리 · 학습 · 평가 · 결정 기록
scripts/      점검 · E2E 확인 · 모델 교체
docs/         구조 · 파이프라인 · 기능 · 테스트
```

모델 학습과 데이터 정리는 단독 작업이고, 촬영에는 5명이 참여했습니다. 카메라 각도 증강과 움직임 요약 특징은 함께 촬영한 팀원의 모델에서 아이디어를 가져와 하나씩 비교한 뒤 넣었습니다.
