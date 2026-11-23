# 2번 담당: 본실험 그래프·PPR 인계

기존 `graph_ppr.py`와 `graphrag_pilot.py`는 문서 링크 파일럿으로 보존한다.
본실험 구현은 `study_graph_ppr.py`에 추가했다.

## 구현한 내용

- spaCy 개체를 NFKC 정규화·casefold·공백 정리 후 완전 일치로 병합한다.
- 문서↔개체 양방향 이분 그래프를 CSR로 저장한다. 개체가 없는 문서도 유지한다.
- 원본 문서 ID를 보존하고 중복·빈 ID, 미등록·중복 시드를 거부한다.
- 통합 실행기가 선정한 균등 시드를 받아 전체 그래프에서 PPR을 계산한다.
- dangling 확률은 문서·개체 전체 노드에 균등 분배한다.
- float64, damping=.85, L1 오차 < 1e-10, 최대 1,000회.
- 문서 노드만 점수 내림차순·문서 ID 오름차순으로 정렬한다.
- 미수렴은 RuntimeError로 전달하며 벡터 결과로 대체하지 않는다.
- 결과·수렴 여부·반복 횟수·시드 ID를 반환한다. 정답을 입력받지 않는다.

## 1번·3번 담당과 연결

1번의 실제 벡터 backend는 `embed_query(question)`와
`vector_search_embedding(embedding, candidate_count)`를 제공해야 한다.
벡터 결과는 `[{"doc_id": "원본 ID", "score": 0.82}, ...]` 형식이다.
상위 결과를 자르기 전에 동점은 문서 ID 오름차순으로 처리한다.

실제 모델을 사용하는 `study_backend.py`와 `create_backend(documents)`를 추가했다.
아래 코드는 1번이 다른 벡터 backend를 제공할 때 적용할 수 있는 대체 연결 예시다.
`create_vector_backend`는 이 대체 예시의 자리표시자이며 실행 명령에 사용하지 않는다.

```python
from study_graph_ppr import DocumentEntityPPR, PPRBackendAdapter, spacy_extractor

def create_backend(documents):
    vector = create_vector_backend(documents)  # 1번의 실제 구현으로 교체
    graph = DocumentEntityPPR(documents, spacy_extractor())
    return PPRBackendAdapter(vector, graph)
```

`documents`에는 정답이 없는 문서만 전달한다. ID/text 형식 변환은
현재 `integration.run --dataset` 로더에서 수행한다.
시드 상위 5개 선정·균등 확률 부여·전체 시간 측정·채점은 통합 실행기가 한다.
시드의 검색 점수가 음수여도 통합 단계에서 부여한 균등 확률만 PPR에 전달된다.

실제 `study_backend.experiment_metadata()`가 모델 commit, spaCy 모델 버전,
설정과 로컬 모델·그래프·벡터 파일 SHA-256을 수집한다.
일반 대체 연결용 어댑터는 확인하지 않은 메타데이터를 반환하지 않는다.

## 검증과 남은 작업

```powershell
& "C:\Users\qmfka\anaconda3\python.exe" -B -m unittest discover -v
```

새 테스트는 작은 그래프의 선형방정식 직접해와 PPR을 비교하고,
확률 합, dangling, 시드 밖 문서 회수, 정규화·중복 개체,
ID·시드 검증, 미수렴, 통합 호출 규격을 확인한다.
합성 개체와 벡터로 수행하는 규격 테스트이며 실제 모델 품질 평가가 아니다.

실제 모델 환경 준비·실행 방법은 `docs/study-backend.md`를 참고한다.
`verify_study_handoff.py`는 고정된 개발 20문항 × 두 방식 × 3회를 실행하고,
10개 워밍업 시도와 120개 본 측정 시도의 결과·시간·오류를 검증한다.
실제 결과는 실행 폴더의 `handoff_verification.json`에 기록한다.
이 검증은 최종 240문항 성능 결과를 대신하지 않는다.
