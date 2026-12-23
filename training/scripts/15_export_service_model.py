"""서비스용 모델 내보내기 — subject10 최종 프로젝트(웹 서비스)에서 쓸 Joblib·Feature 순서·학습 정보.

왜 body40_whole 인가
  - 서비스에 들어오는 영상(업로드·IP Webcam 짧은 촬영)에는 '동작 구간' 표시가 없다.
    segment 모델은 사람이 표시한 구간만 보고 배웠으므로, 구간을 모르는 영상에는 학습 때와 다른 입력이 들어간다.
  - whole 모델은 영상 전체(동작 전후 서 있는 부분 포함)를 30단계로 편 값으로 배웠다 → 서비스 입력과 같은 모양.
  - 14번 비교에서 body40_seg Val 76.5% vs body40_whole Val 73.5% (5-seed 평균 79.4% vs 77.6%),
    차이는 난수 변동(±4%p) 안이다 → 입력 모양이 맞는 쪽을 고른다.

하는 일
  1) 확인: Train S01~S03 → Validation S04, Test S05 정확도 (방향별로도, 기록용)
  2) 서비스용 최종 학습: 5명(S01~S05) 전부. 평가는 1)의 수치를 README 에 적는다
  3) 저장: artifacts/service/
       action_model.joblib     분류 모델 (17 Class, ExtraTrees)
       action_cnn.pt           시간 순서 1D-CNN (난수 3개, src/temporal_cnn.py) — 서비스는 ExtraTrees 확률과 평균
       feature_columns.json    입력 Feature 이름·순서 (t00_bn_nose_x … d00_… mean_…)
       training_info.json      Class·이름·단계 수·Frame Feature·덧붙인 Feature·창 길이·평가 수치

갱신 기록
  - 11/22 정면·측면 170개, Random Forest 300그루, 1,200 Feature
  - 11/24 오전 정면·측면·뒤 255개 + 좌우 반전 (18번 실험: LOSO 뒷모습 37% → 68%)
  - 11/24 오후 ExtraTrees 1000그루 + 변화량·요약 통계 Feature (19번 실험: S01~S04 4-fold 71.9% → 82.4%)
    · 좌우 반전 복사본은 학습 데이터에만 더한다 (평가는 원본).
  - 11/24 밤 ExtraTrees + 1D-CNN 확률 평균 (21번 실험: 4-fold 82.4 → 88.7, Test S05 78.4 → 83.0)
  - 11/25 Pose 11m + 현장식 증강 (27번 실험: 바로 시작·중간부터·두 번 반복·오래 서 있기로 바꾼 영상 4-fold 73.7 → 87.6,
    원래 영상 89.7 → 90.0, 현장 밀치기 영상 6% → 40%). --aug 는 Frame 별 Sequence 에서 영상마다 변형 N개를 무작위로 더함
  - 11/26 팀원 모델 장점 섞기 후보 (28번 실험): --cam 카메라 각도 증강, --extras 에 kin86(움직임 요약 86개),
    --calibration 확률 보정 계수. 후보는 --out artifacts/candidates/<이름> 에 (서비스 모델 교체는 승인 후)

실행: .venv/bin/python scripts/15_export_service_model.py                                   # 새 구도 영상 없이
      .venv/bin/python scripts/15_export_service_model.py --pose 11m --aug 2 --extra-csv reports/extra/s05_newcam_11m/sequence_dataset_whole.csv
                                                                                                # 지금 서비스 (11/25, 11m + 현장식 증강 + 새 구도 5개)
      .venv/bin/python scripts/15_export_service_model.py --pose 11m --aug 2 --cam 1 --extra-csv reports/extra/s05_newcam_11m/sequence_dataset_whole.csv \
          --out artifacts/candidates/<이름> [--extras velocity,stats,kin86] [--calibration artifacts/candidates/<이름>/calibration.json]
                                                                                                # 11/26 후보 (28번)
      .venv/bin/python scripts/15_export_service_model.py --extra-csv reports/extra/s05_newcam/sequence_dataset_whole.csv
                                                                                                # 11/24 밤 모델 (11n)
      .venv/bin/python scripts/15_export_service_model.py --cnn-seeds ""                       # 11/24 오후 모델 (ExtraTrees 만)
      .venv/bin/python scripts/15_export_service_model.py --model rf --extras "" --cnn-seeds ""   # 11/24 오전 모델
      .venv/bin/python scripts/15_export_service_model.py --model rf --extras "" --views FS --no-flip   # 11/22 모델
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.camera_augment import PITCH_MAX, YAW_MAX, camera_view  # noqa: E402
from src.common import load_script  # noqa: E402
from src.temporal_cnn import CnnEnsemble  # noqa: E402
from src.schema import BODY40, flip_matrix, seq_columns  # noqa: E402
from src.sequence_extras import add_extras, extra_names  # noqa: E402
from src.team_feature_utils import BODY_SCALE_MIN_PX, BODY_SHOULDER_RATIO  # noqa: E402

CFG = json.loads((ROOT / "configs" / "baseline_config.json").read_text(encoding="utf-8"))
SPLIT = json.loads((ROOT / "configs" / "subject_split.json").read_text(encoding="utf-8"))
PROJECT = json.loads((ROOT / "configs" / "project.json").read_text(encoding="utf-8"))
DATA = {"11n": ROOT / "reports" / "dataset" / "sequence_dataset_whole.csv",
        "11m": ROOT / "reports" / "pose_compare" / "yolo11m" / "dataset" / "sequence_dataset_whole.csv"}
OUT = ROOT / "artifacts" / "service"
UNIFIED_MAP = ROOT / "configs" / "unified_label_map.csv"
STEPS = CFG["sequence_steps"]

COLUMNS = seq_columns(STEPS)                          # t00_bn_nose_x … t29_hip_y_img
VIEW_NAMES = {"F": "front", "S": "side", "B": "back"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="FSB", help="학습에 쓸 방향 (F 정면, S 측면, B 뒤)")
    ap.add_argument("--pose", choices=["11n", "11m"], default="11n",
                    help="Pose 모델 (11m = 03번 --pose-model yolo11m-pose.pt --max-fps 30 결과, 27번에서 고름)")
    ap.add_argument("--aug", type=int, default=0,
                    help="현장식 증강: 영상마다 변형(cut·late·double·pad) 몇 개를 무작위로 더할지 (27번: 2)")
    ap.add_argument("--cam", type=int, default=0,
                    help="카메라 각도 증강: 영상마다 yaw·pitch 로 줄인 변형 몇 개를 더할지 (28번, src/camera_augment.py)")
    ap.add_argument("--out", default="", help="저장 폴더 (training 기준). 없으면 artifacts/service")
    ap.add_argument("--calibration", default="",
                    help="확률 보정 calibration.json (28번 --calib). 저장 폴더에 복사하고 training_info 에 적음")
    ap.add_argument("--no-flip", action="store_true", help="좌우 반전 복사본을 더하지 않음")
    ap.add_argument("--model", choices=["et", "rf"], default="et", help="et = ExtraTrees 1000, rf = RandomForest 300")
    ap.add_argument("--extras", default="velocity,stats", help='덧붙일 Feature (velocity, stats). 없으면 ""')
    ap.add_argument("--cnn-seeds", default="42,0,1",
                    help='1D-CNN 난수 (쉼표). 여러 개면 확률 평균. 없으면 "" → ExtraTrees 만 (GPU 있으면 약 1분)')
    ap.add_argument("--cnn-width", type=int, default=128,
                    help="1D-CNN 채널 폭 (22번: 64 → 128 이 4-fold 90.2 → 91.7, Test S05 86.3 → 88.2). 예전 모델은 64")
    ap.add_argument("--repo-ids", action="store_true",
                    help="Class 를 이 저장소 번호(A01..)로. 기본은 팀 통일 번호(A001.., unified_label_map.csv)")
    ap.add_argument("--extra-csv", default="",
                    help="최종 학습에만 더할 Sequence CSV (쉼표). 예: reports/extra/s05_newcam/sequence_dataset_whole.csv "
                         "— 기록용 평가(Train S01~S03)에는 넣지 않음")
    return ap.parse_args()


def make_model(kind: str):
    m = CFG["model"]
    if kind == "rf":
        return RandomForestClassifier(n_estimators=m["n_estimators"], max_depth=m["max_depth"],
                                      random_state=m["random_state"], class_weight=m["class_weight"], n_jobs=-1)
    return ExtraTreesClassifier(n_estimators=1000, random_state=m["random_state"], class_weight="balanced", n_jobs=-1)


def subjects(key: str) -> list[str]:
    return SPLIT["main"][key]


def clip_seconds() -> list[float]:
    """학습 영상(whole) 길이 — 서비스에서 긴 영상을 나눌 창 길이의 근거"""
    secs = []
    for r in csv.DictReader((ROOT / "configs" / "approved_clip_manifest.csv").open(encoding="utf-8-sig")):
        p = ROOT / r["sequence_file"]
        if p.exists():
            t = pd.read_csv(p, usecols=["time_sec"])["time_sec"]
            secs.append(float(t.iloc[-1] - t.iloc[0]))
    return secs


def main() -> None:
    args = parse_args()
    views, flip = list(args.views), not args.no_flip
    extras = [e for e in args.extras.split(",") if e]
    df = pd.read_csv(DATA[args.pose])
    df = df[df.view.isin(views)].reset_index(drop=True)
    extra = pd.concat([pd.read_csv(ROOT / p) for p in args.extra_csv.split(",") if p.strip()] or [df.iloc[:0]],
                      ignore_index=True)
    acts = {r["action_id"]: r for r in csv.DictReader((ROOT / "configs" / "action_classes.csv").open(encoding="utf-8-sig"))}
    if not args.repo_ids:
        # 서비스·대시보드는 팀 통일 번호·이름(A001 kiosk_tap 키오스크 두드리기 ..)으로 보여 준다 (11/24).
        # 순서가 같아(A01→A001 …) 학습 결과·예측은 이 저장소 번호로 학습한 것과 같다.
        umap = [r for r in csv.DictReader(UNIFIED_MAP.open(encoding="utf-8-sig")) if r["kind"] == "action"]
        to_u = {r["team_repo_id"]: r["unified_id"] for r in umap}
        acts = {r["unified_id"]: {"action_label": r["unified_label"], "name_ko": r["unified_name_ko"],
                                  "category": acts[r["team_repo_id"]].get("category", ""),
                                  "repo_action_id": r["team_repo_id"]} for r in umap}
        df["action_id"] = df["action_id"].astype(str).map(to_u)
        assert df["action_id"].notna().all()
        if len(extra):
            extra["action_id"] = extra["action_id"].astype(str).map(to_u)
            assert extra["action_id"].notna().all()
    y = df["action_id"].astype(str).to_numpy()
    names = COLUMNS + extra_names(BODY40, STEPS, extras)
    assert add_extras(df[COLUMNS].to_numpy(float), STEPS, len(BODY40), extras).shape[1] == len(names)

    cnn_seeds = [int(x) for x in args.cnn_seeds.split(",") if x.strip()]
    frames = {}
    out_dir = ROOT / args.out if args.out else OUT
    if args.aug or args.cam:                        # 현장식 증강은 Frame 별 Sequence 에서 다시 만든다 (27번과 같은 함수)
        fr = load_script("27_field_robust.py")
        frames = {c["clip_id"]: c for c in fr.load_clips(args.pose)}
        for p in [p for p in args.extra_csv.split(",") if p.strip()]:
            for cid in pd.read_csv(ROOT / p)["clip_id"]:
                t, v = fr.read_frames((ROOT / p).parent / "sequences" / f"{cid}_sequence.csv")
                frames[cid] = {"clip_id": cid, "t": t, "v": v, "seg_start": t[0], "seg_end": t[-1]}

    def augmented(part: pd.DataFrame):
        rng = np.random.default_rng(42)
        seqs, ys = [], []
        for cid, aid in zip(part.clip_id, part.action_id.astype(str), strict=True):
            c = frames[cid]
            kinds = ["orig", *rng.choice(["cut", "late", "double", "pad"], args.aug, replace=False)]
            for k in kinds:
                seqs.append(fr.window(*fr.variant(c, k, rng if k != "orig" else None), "whole"))
                ys.append(aid)
            for _ in range(args.cam):               # 28번 build_train 과 같은 순서로 난수를 쓴다
                k = str(rng.choice(kinds))
                t, v = fr.variant(c, k, rng if k != "orig" else None)
                seqs.append(fr.window(*camera_view(t, v, rng), "whole"))
                ys.append(aid)
        return np.stack(seqs).reshape(len(seqs), -1), np.array(ys)

    def train(part: pd.DataFrame):
        """(ExtraTrees, 1D-CNN 묶음 또는 None)"""
        Xb = part[COLUMNS].to_numpy(float)
        yp = part["action_id"].astype(str).to_numpy()
        if args.aug or args.cam:
            Xb, yp = augmented(part)
        if flip:                                   # 좌우 반전 사본은 학습에만 (평가는 원본)
            Xb, yp = np.vstack([Xb, flip_matrix(Xb, STEPS)]), np.concatenate([yp, yp])
        tree = make_model(args.model).fit(add_extras(Xb, STEPS, len(BODY40), extras), yp)
        cnn = None
        if cnn_seeds:
            idx = {c: i for i, c in enumerate(tree.classes_)}      # CNN 출력 순서 = ExtraTrees classes_ 순서
            # 열 우선 배치로 (예전 DataFrame 과 같게): CNN 정규화의 float32 평균은 더하는 순서(배치)에 따라 마지막 자리가
            # 달라지고, 그 차이만으로 결과가 바뀐다 (C 배치로 돌리면 Val 96.1→98.0, Test S05 88.2→84.3)
            cnn = CnnEnsemble.fit(np.asfortranarray(Xb), np.array([idx[a] for a in yp]), STEPS, len(BODY40),
                                  len(tree.classes_), cnn_seeds, width=args.cnn_width)
        return tree, cnn

    def predict(models, Xb: np.ndarray) -> np.ndarray:
        tree, cnn = models
        p = tree.predict_proba(add_extras(Xb, STEPS, len(BODY40), extras))
        if cnn is not None:
            p = (p + cnn.predict_proba(Xb)) / 2
        return tree.classes_[p.argmax(1)]

    Xbase = df[COLUMNS].to_numpy(float)

    # 1) 기록용 평가 (Train S01~S03) — 방향별로도 적음
    tr = df.subject_id.isin(subjects("train")).to_numpy()
    model = train(df[tr])
    ev = {}
    for name, key in (("validation_S04", "validation"), ("test_S05", "test")):
        m = df.subject_id.isin(subjects(key)).to_numpy()
        p = predict(model, Xbase[m])
        ev[name] = {"accuracy": round(float(accuracy_score(y[m], p)), 4),
                    "macro_f1": round(float(f1_score(y[m], p, average="macro")), 4), "clips": int(m.sum())}
        for v in views:
            mv = (df.view.to_numpy()[m] == v)
            ev[name][f"accuracy_{VIEW_NAMES[v]}"] = round(float(accuracy_score(y[m][mv], p[mv])), 4)
    print("평가 (Train S01~S03):", ev)

    # 2) 서비스용: 5명 전부 (+ --extra-csv 새 구도 영상)
    final, final_cnn = train(pd.concat([df, extra], ignore_index=True))
    secs = clip_seconds()

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out_dir / "action_model.joblib", compress=3)
    if final_cnn is not None:
        final_cnn.save(out_dir / "action_cnn.pt")
    elif (out_dir / "action_cnn.pt").exists():
        (out_dir / "action_cnn.pt").unlink()          # ExtraTrees 만 내보낼 땐 예전 CNN 을 남기지 않음
    calibration = None
    if args.calibration:
        calibration = json.loads((ROOT / args.calibration).read_text(encoding="utf-8"))
        if (ROOT / args.calibration).resolve() != (out_dir / "calibration.json").resolve():
            (out_dir / "calibration.json").write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "feature_columns.json").write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    classes = [str(c) for c in final.classes_]
    params = {k: v for k, v in final.get_params().items() if k in ("n_estimators", "max_depth", "class_weight",
                                                                    "random_state", "max_features")}
    info = {
        "model": type(final).__name__,
        "feature_set": "body40",
        "window": "whole",
        "train_augmentation": ({"kinds": ["cut", "late", "double", "pad"], "per_clip": args.aug,
                                "code": "scripts/27_field_robust.py variant"} if args.aug else None),
        "camera_augmentation": ({"per_clip": args.cam, "yaw_max_deg": YAW_MAX, "pitch_max_deg": PITCH_MAX,
                                 "code": "src/camera_augment.py camera_view"} if args.cam else None),
        "calibration": ({"file": "calibration.json", "features": calibration["features"],
                         "source": calibration.get("source", "")} if calibration else None),
        "sequence_steps": STEPS,
        "frame_features": BODY40,
        "sequence_extras": extras,
        "n_features": len(names),
        "classes": classes,
        "class_info": {c: {"label": acts[c]["action_label"], "name_ko": acts[c]["name_ko"],
                           "category": acts[c].get("category", ""),
                           **({"repo_action_id": acts[c]["repo_action_id"]} if "repo_action_id" in acts[c] else {})}
                       for c in classes},
        "class_ids": "repo" if args.repo_ids else "unified",
        "ensemble": ({"cnn_file": "action_cnn.pt", "cnn_seeds": cnn_seeds, "cnn_width": args.cnn_width,
                      "combine": "mean(ExtraTrees, 1D-CNN)",
                      "code": "src/temporal_cnn.py"} if final_cnn is not None else None),
        "model_params": params,
        "pose": {"model": f"yolo{args.pose}-pose.pt", "image_size": PROJECT["image_size"],
                 "person_confidence": PROJECT["person_confidence"],
                 "keypoint_confidence": PROJECT["keypoint_confidence"]},
        "valid_frame_rule": {"min_valid_frames": CFG["min_valid_frames"], "min_valid_ratio": CFG["min_valid_ratio"]},
        "body_scale": {"shoulder_ratio": BODY_SHOULDER_RATIO, "min_px": BODY_SCALE_MIN_PX},
        "train_clip_seconds": {"min": round(min(secs), 2), "median": round(float(np.median(secs)), 2),
                               "max": round(max(secs), 2)},
        "trained_on": f"{', '.join(sorted(df.subject_id.unique()))} ({len(df)} clips, {df.action_id.nunique()} actions x {len(views)} views x {df.subject_id.nunique()} people)"
                      + (f" + new camera {len(extra)} clips" if len(extra) else ""),
        "views": [VIEW_NAMES[v] for v in views],
        "flip_augmentation": flip,
        "extra_training_clips": int(len(extra)),
        "evaluation_train_S01_S03": ev,
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "training_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    size = (out_dir / "action_model.joblib").stat().st_size / 1e6
    print(f"saved {out_dir.relative_to(ROOT)}: {info['model']} joblib {size:.1f} MB, {len(names)} features, {len(classes)} classes")
    print("학습 영상 길이(s):", info["train_clip_seconds"])


if __name__ == "__main__":
    main()
