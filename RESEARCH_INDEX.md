# 연구 인덱스

갱신일: 2026-11-29. 이 인덱스의 상대 링크는 모두 ZIP 내부 경로다. `repository_path`는 ZIP 밖 원래 저장소 위치이며, 보존된 복사본은 `evidence/lk_grvla/` 아래에 있다.

## LK-GRVLA 핵심 질문

| 질문 | 먼저 읽을 문서 | 직접 근거 |
|---|---|---|
| 왜 TAPNext++에서 LK로 바뀌었나? | [전환 결정](decision_records/2026-11-24_lk_frontend_transition.md), [frontend 전환](lk_grvla/frontend_transition_and_implementation.md) | [LK 커밋 patch](evidence/lk_grvla/git/da35ebd_lk_frontend_transition.patch), [open-loop summary](evidence/lk_grvla/original_artifacts/outputs/surface_point_tracking_replay/31032817023540e8badc55b74cd1bae2/summary.json) |
| 무엇이 바뀌고 무엇이 유지됐나? | [frontend 전환](lk_grvla/frontend_transition_and_implementation.md) | [LK 구현](evidence/lk_grvla/source_snapshots/visual/lk_surface_tracking.py), [폐루프 evaluator](evidence/lk_grvla/source_snapshots/evaluation/surface_mamba_controller.py) |
| 최종 상태·그래프·정책 인터페이스는? | [아키텍처](lk_grvla/architecture_and_interface.md) | [State36](evidence/lk_grvla/source_snapshots/recurrent/surface_state.py), [Feature44/Mamba](evidence/lk_grvla/source_snapshots/recurrent/surface_mamba.py), [GNN](evidence/lk_grvla/source_snapshots/graph/gated_mpnn.py) |
| 어떤 가중치를 재사용했나? | [checkpoint provenance](lk_grvla/checkpoint_and_training_provenance.md) | [release manifest](evidence/lk_grvla/original_artifacts/outputs/surface_mamba_fixed_hole_final_release/release_manifest.json), [checkpoint inspection](evidence/lk_grvla/checkpoint_inspection.json) |
| Fixed/Moving 결과는? | [평가](lk_grvla/fixed_moving_evaluation.md) | [평가 source manifest](evidence/lk_grvla/original_artifacts/outputs/vast_backups/lk_grvla/62113341/transfer_manifest.json), [seed 목록](evidence/lk_grvla/original_artifacts/outputs/paired_policy_evaluation/reserved_baseline_comparison/evaluation_seeds.json) |
| 학습 비용은? | [학습 비용](lk_grvla/training_compute_cost.md) | [비교 CSV](evidence/lk_grvla/original_artifacts/outputs/compute_cost_benchmark_followup/compute_cost_comparison_raw.csv) |
| 추론 latency/memory는? | [추론 비용](lk_grvla/inference_latency_and_memory.md) | [M4 summary](evidence/lk_grvla/original_artifacts/outputs/lk_model_audit/0fc5169211024c7c85980d486624512f/summary.json), [RTX 전송 manifest](evidence/lk_grvla/original_artifacts/outputs/vast_backups/lk_grvla/62115005/transfer_manifest.json) |
| dataset과 storage는? | [dataset/storage](lk_grvla/dataset_and_storage.md) | [storage summary](evidence/lk_grvla/original_artifacts/outputs/lk_model_audit/storage_summary.json), [State36 파일 hash](evidence/lk_grvla/original_artifacts/outputs/lk_model_audit/state36_files.json) |
| 무엇이 직접 검증되지 않았나? | [검증과 한계](lk_grvla/verification_and_limitations.md) | [검증 결과](evidence/lk_grvla/verification_results.json), [artifact inventory](evidence/lk_grvla/artifact_inventory.json) |
| 전환 후 어떤 변경이 있었나? | [구현 이력](lk_grvla/implementation_history.md) | [관련 Git history](evidence/lk_grvla/git/relevant_history.tsv) |

## 보존된 원문

- 기존 2026-10-29 연구 문서와 Plan A evidence 147개는 경로와 바이트를 유지했다. 당시 인덱스 역할은 [이전 README](history/2026-11-29_lk_archive_update/README_ARCHIVE_before_update.md)에서 찾을 수 있다.
- 전환 직전/후 저장소 연구 보고서는 `evidence/lk_grvla/source_snapshots/docs/` 아래 원래 경로로 보존했다. TAPNext++ 설명은 [tapnextpp.md](evidence/lk_grvla/source_snapshots/docs/tapnextpp.md), corner detector는 [corner_detection.md](evidence/lk_grvla/source_snapshots/docs/corner_detection.md), 이전 pipeline release는 [final_pipeline_summary.md](evidence/lk_grvla/source_snapshots/docs/visual-graph-integration/final_pipeline_summary.md)를 본다.
- 사용자가 제공한 갱신 전 독립 문서는 [TEAM_CONTEXT 이전본](history/2026-11-29_lk_archive_update/TEAM_CONTEXT_supplied_before_verification.md)과 [RESEARCH_INDEX 이전본](history/2026-11-29_lk_archive_update/RESEARCH_INDEX_supplied_before_verification.md)에 원바이트 그대로 보존했다.

## 증거 상태

- `VERIFIED`: 현재 코드나 보유 원본 artifact에서 직접 확인.
- `RECOMPUTED`: 저장 수치 또는 원본 행에서 다시 계산. 보고 수치에서 계산했으면 그 의존성을 함께 표시.
- `REPORTED`: 문서/이전 aggregate에는 있으나 현재 원본 artifact가 없음.
- `INFERRED`: 코드·Git 이력으로 추론.
- `NOT_VERIFIED`: 필요한 자료 미확보.
- `NOT_TESTED`: 이번 갱신에서 실행하지 않음.

대량 checkpoint, dataset, rollout JSONL, 영상, profiler trace는 포함하지 않았다. 경로·바이트·hash 및 확보 상태는 JSON evidence에 남겼다.
