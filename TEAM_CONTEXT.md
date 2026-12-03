# LK-GRVLA 팀 컨텍스트

갱신일: 2026-11-29 (Asia/Seoul)  
검증 기준 저장소: `graph-recurrent-VLA`, `develop`, `42e2efcedbba32cb7675712d5f9432357fee0231`

## 현재 기준선

현재 프로젝트 관리상 메인 모델은 2026-11-24 전환된 **LK-GRVLA**이다. 이는 language-conditioned end-to-end VLA가 아니라, ManiSkill `PegInsertionSide-v1`에서 RGB-D를 객체 중심 상태로 변환해 7차원 제어 명령을 내는 폐루프 조작 정책이다. 이 “공식 메인” 지위는 사용자가 제공한 기존 팀 문서에서 `REPORTED`이며, LK 구현과 기본 선택 로직은 커밋 `da35ebd5542637321e31c8b6a69df5d9fefe8010` 및 현재 코드에서 `VERIFIED`되었다.

데이터 흐름은 다음과 같다.

`512×512 RGB-D → 의미론적 3D corner 20개(Peg 8, Box 8, Hole 4) + Peg LK surface point 32개 → Surface-Context Tracker → Vertex Edge-Gated GNN → Object21 + Robot15 = State36 → Feature44 → 단일 graph-only Surface-Mamba → Action7`

32개 surface point는 GNN node가 아니다. Peg corner query에만 제공되는 같은 프레임의 spatial context이다. Tracker는 관측 corner를 통과시키고, 과거에 본 occluded slot을 예측하며, never-seen slot은 graph에서 무효로 유지한다.

## 고정 가중치

| 모듈 | 선택 지점 | 파라미터 | 파일 바이트 | SHA-256 |
|---|---:|---:|---:|---|
| Surface-Context Tracker | epoch 443 | 49,587 | 1,285,283 | `f98c4ef1c77d25fa059e9f9cf048fb1f190bcf74302a0fe1367bfe1341236afc` |
| Vertex Edge-Gated GNN | epoch 62 | 235,183 | 977,140 | `0f4d9d6fd6ce615125698e243b259fad92557a3f5c5848aafe24a85277720241` |
| graph-only Surface-Mamba | step 6900 | 155,303 | 1,920,379 | `48d07bbc9c86cc4476cd3e32c5b13aa4a6270af80fe924b804cf783dfc64e4ec` |
| 합계 |  | 440,073 |  |  |

파일과 hash 재사용은 `VERIFIED`되었다. LK 전환 커밋은 frontend 코드·설정·테스트만 바꾸고 이 checkpoint들을 바꾸지 않았다. 새 checkpoint나 fine-tuning 기록도 발견되지 않았으므로 “LK 전환 후 추가 학습 없음”은 강하게 뒷받침되지만, 독립된 전환 전 checkpoint 복제본끼리의 바이트 대조는 없었다.

## 성능 상태

| 조건 | LK-GRVLA | TAPNext++ graph-only 이전 모델 | 근거 상태 |
|---|---:|---:|---|
| Fixed-hole, 300 seeds | 196/300 (65.33%) | 193/300 (64.33%) | LK `REPORTED`; TAP `VERIFIED` |
| Moving-hole, 300 paired seeds | 162/300 (54.00%) | 165/300 (55.00%) | LK `REPORTED`; TAP `VERIFIED` |

Moving-hole 보고 교차표는 both success 150, both failure 123, LK only 12, TAPNext++ only 15이다. 이 네 수에서 exact two-sided McNemar p=`0.7011080384`를 `RECOMPUTED`했다. 현재 체크아웃에는 LK 원시 summary/rollout이 없고, 원격 전송 manifest에 원본의 경로·크기·SHA만 남아 있다. 그러므로 이 결과를 동등성 또는 비열등성 증명으로 해석하지 않는다.

단일 149-frame open-loop replay에서 LK surface tracking은 1.168 ms, TAPNext++는 22.907 ms였고 전체 frontend는 각각 66.497 ms와 88.391 ms였다(`VERIFIED`). Peg-center 및 tip-to-hole 전체 오차는 거의 같았지만 insertion 구간 LK tip-to-hole 오차는 4.599 mm로 TAPNext++ 4.111 mm보다 컸다. 이 replay 하나만으로 폐루프 우월성을 주장하지 않는다.

## 비용·저장공간

- 선택 checkpoint까지의 학습 시간: Tracker 5,234.94 s, GNN 827.76 s, Mamba 2,176.67 s; 합 8,239.38 s = 2.289 h. Tracker/GNN 시간은 후속 추정, Mamba 시간은 로그 추출이다.
- 계수 가능한 학습 FLOPs 추정: 5.415 + 2.689 + 0.00890 = 약 8.113 PFLOPs. validation, cache 생성, 확인되지 않은 optimizer 연산은 범위 밖이다.
- LK 전환 추가 학습 비용은 0으로 판단한다. 기존 TAPNext++ cache 생성을 포함한 5.284 GPU-worker-hours는 LK-GRVLA 학습 총량으로 쓰지 않는다.
- M4 Pro 원본 summary: observation-to-action 32.584 ms mean / 42.633 ms p95, simulator 포함 39.616 / 52.898 ms. 학습형 세 모듈만 65.189 MFLOPs/action mean이다.
- RTX 3090 수치(72.40/79.80 ms, 학습형 모듈 65.468 MFLOPs/action)와 ACT/DP latency는 원본 summary가 현재 체크아웃에 없어 `REPORTED`이다. 원격 manifest의 원본 hash는 보존했다. 하드웨어가 다른 측정끼리 우열을 비교하지 않는다.
- Mamba train+validation NPZ: 80,995,802 bytes, 720+90 episodes, 104,726 frames. Feature44 FP32의 논리 크기 176 bytes/frame과 실제 NPZ 크기는 별개다.

## 중요한 역사 구분

- 2026-11-20 release manifest는 TAPNext++ frontend와 mixed five-Mamba ensemble(241/300)을 당시 최종 release로 기록한다. 이는 이후 LK 단일 graph-only 기준선과 다른 역사적 모델이다.
- fixed graph-only 193/300 및 moving fixed-checkpoint baseline 165/300은 현재 LK 비교의 이전 모델 수치다.
- moving-hole adapted Mamba 180/300은 별도 적응 연구이며 공식 고정 checkpoint를 대체하지 않는다.
- State38+GRU, mixed five-Mamba, ACT, DP 결과를 LK 단일 graph-only 성능으로 합치지 않는다.

## 읽기 순서

1. [전환 결정](decision_records/2026-11-24_lk_frontend_transition.md)
2. [아키텍처와 인터페이스](lk_grvla/architecture_and_interface.md)
3. [평가](lk_grvla/fixed_moving_evaluation.md)
4. [checkpoint provenance](lk_grvla/checkpoint_and_training_provenance.md)
5. [검증 한계](lk_grvla/verification_and_limitations.md)

근거 상태와 원본 위치는 [verification_results.json](evidence/lk_grvla/verification_results.json)과 [source_locations.json](evidence/lk_grvla/source_locations.json)에 정규화해 두었다.
