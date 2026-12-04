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

## 하이브리드 구조 검증: 층별 교체 실험

주장: **상위 판단은 RL → 목표 근처까지는 규칙 기반 모션 플래닝(MP) → 마지막 미세 조절은 모방학습(IL)**.
검증 방법: 한 층씩 다른 방식으로 바꾸고 나머지는 고정해서, 그 층에 그 방식을 쓴 것이 맞는지 확인합니다. 모든 결과는 재현 가능한 스크립트(`tools/`)와 로그(`logs/`)에서 나왔습니다.

### 2층 — 접근: 규칙 기반 MP vs 학습(BC) ✅ 주장 지지

`python tools/approach_ablation.py all` — RB-Y1 오른팔, 도킹 후 작업 자세에서 접힌 팔 → 부품 위 관측 자세. MP 시연 800개(장애물 포함 400개 추가)로 BC 학습. 판정은 MP와 같은 안전 조건(충돌, 테이블 위 저고도 통과, 관절 한계)으로 조밀하게 검사.

| 조건 (각 200회) | MP 성공 | MP 위험 동작 | BC 성공 | BC 위험 | BC+장애물학습 성공 | 위험 |
|---|---|---|---|---|---|---|
| 학습 분포 | 200 | **0** | 197 | 3 | 199 | 0 |
| 학습 범위 밖 목표 | 182 (18 거부) | **0** | 84 | 44 | 64 | 59 |
| 처음 보는 장애물 | 153 (47 거부) | **0** | 0 | 200 | 130 | 66 |

MP는 600회 중 위험 동작 0회 — 안전한 경로가 없으면 **거부**합니다(상위 층이 복구·재결정 가능). 학습 정책은 학습 분포에서만 MP와 비슷하고, 분포 밖에서는 22–30%가 위험 동작, 장애물을 학습하지 않으면 전부 충돌합니다. 이 실험에서 MP 자체의 안전 결함 2개를 찾아 고쳤습니다(직선 이동 구간에 충돌 검사가 없었음, 관절 이동 검사 간격이 고정 25개라 얇은 장애물을 건너뜀).

### 1층 — 상위 판단: RL vs 규칙 vs 모델 기반 플래너 ❌ 이 시뮬레이션에서는 지지되지 않음

시간 모델을 물리 실측 104건으로 보정(`tools/fit_time_model.py`, 잔차 4.8 s)한 뒤 비교. 모두 행동 마스킹 사용, 5000 에피소드 평균 전달 가치.

| 과제 | RL + 마스킹 | RL, 마스킹 없음 | Greedy | 플래너(MPC) | Nearest |
|---|---|---|---|---|---|
| 정적 (v2, 부품 4개) | 3.82 | 3.22 | **4.50** | 4.49 | 3.66 |
| 동적 도착 + 대기 (`dhca/dynamic_decision.py`) | 7.85 | 7.78 | **8.36** | 8.16 | 7.54 |
| 동적 + 미지의 파지 실패(B 50%) — **사전 선언 판정** | 7.28 | 7.11 | **8.12** | 8.08 | 7.58 |

- 정적 과제에서 Greedy = 전수 탐색 플래너 → 판단 층이 개선할 여지 자체가 없는 과제.
- 동적 과제와, RL에 유리하도록 설계하고 **실행 전에 판정 기준을 정한** 모델 불일치 과제에서도 RL이 Greedy에 못 미침 → 실패로 기록.
- 물리 시뮬레이션(30 에피소드)에서도 RL 4.5 vs Greedy 4.9. 보정 후 예산 초과는 RL 8/10 → 0/10.
- 마스킹의 효과는 확인: 무효 행동 0 (마스킹 없으면 에피소드당 0.016–0.06), 정적 과제에서 3.22 → 3.82.
- 학습기 해상도 점검: 시간 구간을 15 s → 5 s로 줄이고 학습을 1.5M → 3M 에피소드로 늘려도 RL 7.85 ± 0.06 (변화 없음, 상태 수 약 13.4만) vs Greedy 8.36. 시간 구간 거칠기는 RL 열세의 원인이 아님 (`python tools/dynamic_bench.py --bucket 5 --episodes 3000000 --tag _bucket5`).
- 한계: 표 형식 Q-learning만 시험. 연속 상태 입력의 심층 RL(PPO 등)은 시험하지 않았음.

### 3층 — 미세 조절(키트 삽입): IL vs 규칙 ❌ 이 시뮬레이션에서는 지지되지 않음

`python tools/fine_ablation.py` — 1.5 mm 공차 삽입, 테스트 시 정답 정보 없음, 각 300회.

| 방법 | 인식 오차 1.3 mm (학습) | 2.5 mm (분포 밖) | 최대 힘 p95 |
|---|---|---|---|
| 규칙: 직선 하강 | 74.0% | 32.0% | 31.6 N |
| **규칙: 힘 기반 나선 탐색** | **100%** | **87.3%** | 20.3 N |
| IL: 위 규칙의 행동 복제(BC) | 97.3% | 63.7% | 55.1 N |
| IL: 정답을 아는 교사로부터 DAgger | 40.0% | 19.7% | 40.7 N |

교사는 규칙이므로 BC는 교사를 넘을 수 없고, 분포 밖에서 더 약하고 더 세게 누릅니다. 정답을 아는 교사(100%, 1.25 s)를 따라 하는 DAgger 학생은 부분 관측 때문에 실패 — 테두리 위에서는 센서로 방향을 알 수 없어 "움직이지 않기"를 학습합니다.

### 결론

| 층 | 주장 | 근거 |
|---|---|---|
| 판단 | RL | ❌ 규칙(Greedy)이 같거나 나음. 단, 마스킹은 유효 |
| 접근 | 규칙 기반 MP | ✅ 위험 동작 0 / 600, 학습 정책은 분포 밖에서 22–100% 위험 |
| 미세 조절 | IL | ❌ 힘 기반 규칙이 더 강건 |

이 시뮬레이션이 지지하는 것은 **"안전이 걸린 중간 층은 검증 가능한 규칙 기반이어야 한다"**는 부분이고, "학습이 판단·미세 조절 층에서 규칙보다 낫다"는 아직 증거가 없습니다. 이 시뮬레이션은 규칙을 쓰기 쉬운 환경(강체, 모따기 있는 포켓, 정확한 힘 센서, 단순한 판단 과제)이라 학습 쪽에 불리합니다. 학습 층의 가치를 보이려면 규칙을 쓰기 어려운 조건이 필요합니다: 변형체·불규칙 형상 부품, 사람 시연, 판단 여지가 큰 과제(다수 로봇, 긴 근무, 우선순위 변동).
