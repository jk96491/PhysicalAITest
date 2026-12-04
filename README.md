# DHCA Sim — Distributed Hybrid Control Architecture (v1)

> "Flexible decisions (RL), precise actions (MP)"

MuJoCo 공장 셀에서 Franka Panda가 우선순위가 다른 부품을 골라 집어서 출하 토트에 담는 시뮬레이션입니다. 판단(학습)과 실행(결정론적 제어)을 4단계로 분리했습니다.

| Stage | 역할 | 구현 (v1) | 파일 |
|---|---|---|---|
| 1. Decision AI (RL) | 다음에 할 스킬 선택 (PICK i / PLACE / FINISH) | Tabular Q-learning + **Action Masking** | `dhca/decision.py` |
| 2. Approach Motion (MP) | 관측 자세까지 안전하게 접근 | Safe-height corridor 플래너, DLS IK, min-jerk 궤적, 다중 시드·대칭 재계획 | `dhca/skills.py`, `dhca/control.py` |
| 3. Coordinate Estimation | mm 단위 위치·자세 추정 | Eye-in-hand RGB-D → 포인트클라우드 → 최소면적 사각형 → 6D(x, y, z, yaw) | `dhca/perception.py` |
| 4. Precise Manipulation (MP) | 파지·검증·배치 | IK 직선 하강, 대칭 파지 선택, **촉각(접촉력) 파지 검증**, 리프트 검증 | `dhca/skills.py` |
| Safety Guard | 제어 계층의 물리 제약 마스킹 | 작업공간 / 관절 한계 / IK 연속성 / FK 스윕 / 실시간 접촉 감시 → 위반 시 복구 | `dhca/control.py` |

모든 동작은 **실행 전에 전체 경로를 계획하고 검증**합니다. 실패하면 대안 후보로 재계획하고, 후보가 모두 실패할 때만 `SafetyViolation`을 발생시킵니다. 위반이 나면 복구 → 재인식 → 판단 계층 재결정 순서로 루프를 닫습니다.

## 설치 & 실행

```powershell
./setup.ps1                     # pip 패키지 + Franka/RB-Y1 모델(mujoco_menagerie) 다운로드
python train_decision.py        # Stage 1 학습 + 베이스라인 비교 (~1분)
python run_demo.py              # 인터랙티브 뷰어 (실시간)
python run_demo.py --record media/dhca_demo.mp4 --headless   # 포트폴리오 영상
python run_demo.py --headless --episodes 20 --quiet          # 배치 벤치마크
python run_demo.py --headless --episodes 20 --policy greedy  # 비교: 고정 우선순위
```

로그는 `logs/`(에피소드별 JSON, 학습 곡선)에, 영상은 `media/`에 저장됩니다.

## v1 결과 (RTX 3060 / i7-10700F)

**Stage 1: 추상 태스크 MDP, 5000 에피소드 평가**

| policy | return | invalid actions/ep |
|---|---|---|
| RL + action masking | **3.76** | 0.000 |
| RL without masking | 3.63 | 0.009 |
| Greedy priority list | 3.55 | 0.000 |
| Random | 2.97 | 0.000 |

마스킹을 쓰면 학습 초반 수렴이 크게 빨라집니다 (2k 에피소드 시점 return 0.41 vs −1.41, `logs/decision_training.json`).

**전체 파이프라인: 물리 시뮬레이션, 6 에피소드**

- 파지 성공 12/12, Safety-guard 개입 0회, 재계획 2회
- 오버헤드 카메라 위치 오차 평균 7.3mm (캘리브레이션 오차 포함) → eye-in-hand 재추정 후 **1.8mm**
- 픽 사이클 타임 약 10초 (sim time)

## 씬 구성

작업대 상판이 z=0입니다. 그 주변에 공장 바닥, 철골 기둥, 천장 조명, 안전 펜스(라이트 커튼, 출입문), 경광등, 제어반(E-stop), 인피드 컨베이어, 오버헤드 카메라 갠트리, 팔레트 랙, CNC 셀, AGV를 배치했습니다. 작업대와 토트를 제외한 장식 요소는 충돌 판정이 없어(contype=0) 물리 결과에 영향을 주지 않습니다. `--no-factory` 옵션으로 기본 씬만 쓸 수도 있습니다.

## v1의 한계 → 다음 개선 로드맵

| 덱 리뷰 지적 | v1 상태 | 다음 단계 |
|---|---|---|
| "Distributed"의 실체 없음 | 단일 프로세스 | 스테이지별 프로세스 분리 (ZeroMQ/ROS 2), 지연 예산 측정, 멀티 로봇 |
| 정량 KPI 부재 | 성공률·오차·사이클 타임·개입 횟수 로깅 | E2E(BC) 베이스라인과 동일 조건 비교, MTBF·가동률 리포트 |
| Stage 3도 OOD에 취약 | 세그멘테이션 = 시뮬레이터 GT (placeholder) | 학습 기반 검출기 교체 + 불확실성 추정 + 신뢰도 낮으면 재관측 |
| RL 필요성 근거 | 예산·가치·리스크 트레이드오프 MDP | 성공확률 prior를 실제 로그로 보정, MaskablePPO, 동적 도착(컨베이어) |
| 실패 복구 루프 | 위반 → 복구 → 재인식 → 재결정 구현 | 실패 유형별 정책, 사람 개입 큐 |
| Residual Policy 용어 | 미구현 | 정석적인 residual RL (MP 출력 + 학습 보정)로 접촉 작업(삽입 등)에 적용 |
| Action Masking 범위 | 태스크 마스크 + 제어 계층 가드 | Control Barrier Function, ISO/TS 15066 속도·분리 감시 |
| 접근 플래너 | Safe-height corridor | RRT*/OMPL 또는 cuRobo, 장애물 많은 셀 |

## v2 / Stage 5

- **v2 (RB-Y1 바퀴형 휴머노이드, 이동 + 양팔 조작)**: [README_v2.md](README_v2.md)
- **Stage 5 (키팅 트레이 정밀 삽입, 1.5 mm 공차, 모방학습)**: `python train_insertion.py` → `python run_insertion.py`
- 선택 의존성(BC 삽입 정책, VLM 플래너): `pip install -r requirements-ml.txt`

## 파일 구조

```
dhca_sim/
├── run_demo.py            # v1 데모 / 벤치마크 / 영상
├── train_decision.py      # v1 Stage 1 학습 + 비교
├── run_mobile.py          # v2 RB-Y1 뷰어 / 영상
├── train_mobile.py        # v2 Stage 1 학습
├── run_nav_preview.py     # v2 Stage 0 (주행·도킹·AGV)만
├── train_insertion.py     # Stage 5 전문가 시연 수집 + IL 학습
├── run_insertion.py       # Stage 5 뷰어
├── tools/kit_bench.py     # Stage 5 RB-Y1 삽입 개발용 벤치
├── models/                # 학습된 정책 (Q-table, BC)
├── dhca/
│   ├── config.py          # v1 파라미터
│   ├── mobile_config.py   # v2 파라미터
│   ├── arm.py             # 로봇 무관 팔 기술(ArmSpec)
│   ├── scene.py           # Panda + 물체 + 카메라 (MjSpec)
│   ├── rby1.py            # v2 씬 (RB-Y1 + 공장 스테이션)
│   ├── factory.py         # 공장 환경
│   ├── control.py         # IK, 궤적 실행, 그리퍼, SafetyGuard
│   ├── perception.py      # Stage 3
│   ├── skills.py          # Stage 2 / 4
│   ├── navigation.py      # Stage 0 (A*, pure pursuit, 도킹, SSM)
│   ├── decision.py        # v1 Stage 1
│   ├── mobile_decision.py # v2 Stage 1
│   ├── insertion.py       # Stage 5 삽입 환경
│   ├── mobile_insertion.py# Stage 5 RB-Y1 실행
│   ├── imitation.py       # Stage 5 모방학습
│   ├── task_spec.py       # Layer 0 → 1 계약 (TaskSpec)
│   ├── vlm_planner.py     # Layer 0 VLM 플래너 (Qwen2.5-VL)
│   ├── pipeline.py        # v1 오케스트레이터
│   └── mobile_pipeline.py # v2 오케스트레이터
└── assets/mujoco_menagerie/   # setup.ps1이 받음 (git 미포함), Apache-2.0, google-deepmind
```
