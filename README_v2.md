# DHCA v2 — RB-Y1 바퀴형 휴머노이드 (이동 + 양팔 조작)

```powershell
python train_mobile.py              # Stage 1 학습 (약 4분)
python run_mobile.py                # 뷰어 (실시간, 1교대 = 240 s)
python run_mobile.py --headless --record media/mobile.mp4
python run_nav_preview.py           # Stage 0만 (주행·도킹·AGV)
```

| Stage | v2 구현 | 파일 |
|---|---|---|
| 1 Decision AI | 시간 예산 MDP, 2개 동시 운반(양팔), 논리 + **시간 마스킹**(배송 가능할 때만 허용), 대칭 축약 Q-learning | `dhca/mobile_decision.py` |
| 0 Navigation | 점유 격자 A* (바퀴축 중심, 회전 반경 반영), pure pursuit, 직선 도킹, 라이다 SSM(속도 비례 보호 영역), AGV 교통 통제 | `dhca/navigation.py` |
| 2 Approach | 상체 숙이기·세우기, 팔별 IK·충돌 검사 경로, 준비 자세 경유 | `dhca/mobile_pipeline.py`, `dhca/skills.py` |
| 3 Coordinate | 헤드 카메라(대략, 약 13 mm) → 손목 카메라(정밀, 약 1 mm) | `dhca/perception.py` |
| 4 Manipulation | 부품 쪽 팔로 파지, 촉각 검증, 운반 자세, 토트 배치(슬롯 대안) | `dhca/skills.py` |

검증 에피소드(seed 0) 결과: 부품 2개 전달, 파지 2/2, 안전 위반 0건, 도킹 오차 30 mm, 주행 25.7 m.

Stage 1 시뮬레이션 벤치마크(5000 에피소드):

| 정책 | 보상(return) |
|---|---|
| RL + 마스킹 | 4.40 |
| RL, 마스킹 없음 | 4.07 |
| Greedy | 4.45 |
| Nearest | 4.22 |

RL은 아직 Greedy를 넘지 못합니다. 마스킹이 학습 속도와 안전성을 높인다는 점은 확인했습니다. RL이 확실한 우위를 가지려면 동적 요소(컨베이어 도착, 고장 등)가 들어간 더 풍부한 과제가 필요합니다. 다음 단계 과제입니다.

v2를 만들면서 해결한 물리·통합 문제: 바퀴 게인과 캐스터 마찰, 바퀴축 중심 기준의 회전 반경, 액추에이터 명령 범위와 관절 범위의 교집합, 팔 자기충돌, 파지 크리프(impratio 100 + noslip), 손가락 커플링 강성, 약한 손목 서보 수렴 대기, 운반 중 물리 동역학, 렌더러 세그멘테이션 ID 버그 회피.
