# 통합·평가 실행기

연구 계획의 전체 질문 기준 채점과 시간 측정을 구현한다. 실제 의미 임베딩·문서–개체 그래프는 `--backend study_backend`로 연결한다. 설치와 실제 개발 검증은 [백엔드 안내](../docs/study-backend.md)를 따른다. `--demo`는 합성 데이터로 실행 흐름을 확인하며 본실험 품질이나 시간을 나타내지 않는다. `graph_ppr.py`와 TF-IDF 파일럿의 알고리즘은 보존했다.

프로젝트 루트에서 실행한다. Windows에서는 `py -3 -X utf8`을 사용할 수 있다.

```powershell
py -3 -X utf8 -m integration.run --demo --retrieval-only
py -3 -X utf8 -m unittest discover -v
```

## 평가 규약

- 기본값: 최대 10개 검색, k=1·2·5·10, 벡터 상위 5개 균등 시드, 개발 질문 5개 워밍업, 질문당 3회 측정, 난수 시드 42.
- 각 질문·반복에서 `random.Random(42)`의 독립 RNG로 vector/PPR 실행 순서를 섞고 실제 순서를 원시 기록에 남긴다. 워밍업도 같은 RNG를 사용한다. 질문 순서는 입력 순서다.
- 두 방식은 각각 임베딩·벡터 검색을 수행한다. PPR이 먼저 실행돼도 독립 실행되며 다른 방식의 성공이나 결과를 요구하지 않는다. 각 방식·반복에서 상위 10개를 한 번 구하고 k별 접두 순위를 채점한다. k마다 재검색하지 않는다.
- Recall = 회수한 근거 문서 수 / 정답 근거 문서 수, Precision = 회수한 근거 문서 수 / k, 모든 근거 회수율 = 전체 근거를 찾았으면 1, 아니면 0. 시드 회수율은 정답 근거 중 상위 5개 시드에 포함된 비율이다. 벡터 방식도 자체 검색의 상위 5개 시드를 기록한다. 시드 수와 평가 k는 별개다.
- 실패·누락 시도의 모든 품질 지표는 0이다. 질문별 반복 품질을 평균한 뒤, **입력 질문 전체를 분모로** 다시 평균한다. 한 방식이 실패해도 다른 방식의 결과를 지우지 않는다. 일부 반복만 실패하면 해당 반복만 0으로 반영한다. 정답 없는 일반 입력도 제외하지 않고 0으로 기록하며, 준비된 HotpotQA 입력은 빈 정답을 거부한다.
- 시간은 성공 시도의 질문별 중앙값을 계산한 뒤, 이 질문별 중앙값들의 평균·중앙값·IQR·p95를 구한다. 실패 시간을 성공 분포에 섞거나 0ms로 대체하지 않는다. 성공 시간이 하나도 없는 질문은 시간 분포에서 제외하며 표본 수와 실패 수를 함께 기록한다. 실패 시간은 별도 원시 기록과 별도 통계에 남긴다. 분위수는 정렬 위치 `(n-1)*p`의 선형 보간이다.
- 질문 유형별로 동일한 지표와 시간을 기록한다. `all`이 전체 질문 기준이며 `bridge`, `comparison`은 각 유형 전체가 분모다.

PPR 전체 시간은 질문 임베딩·벡터 검색·균등 시드 선정·PPR·문서 정렬 및 결과 검증을 모두 포함한다. 초기 모델/문서/그래프 준비, 품질 계산, 파일 쓰기, 선택적 답변 생성은 제외한다. 백엔드 준비 시간은 `config.json`에 별도로 기록한다. 백엔드는 질문 임베딩/검색 결과 캐시를 사용하지 않고 반환 전에 실제 연산을 완료해야 한다. CPU를 사용하는 연구 설정을 메타데이터에 기록한다.

## 본실험 백엔드 연결

`my_backend`는 팀이 작성할 Python 모듈 이름이며 저장소에 포함된 모델이 아니다. `create_backend(documents)`에는 정답이 없는 문서만 전달한다. 질문 텍스트와 선택된 시드 외에 정답을 검색기로 전달하지 않는다.

```python
def create_backend(documents):
    # doc_id, title, text, 원본 sentences 등을 포함한 문서 리스트.
    # 고정 revision의 모델과 문서–개체 그래프/벡터 인덱스를 여기서 준비.
    return backend

backend.embed_query(question)
# -> 질문 임베딩
backend.vector_search_embedding(embedding, candidate_count)
# -> [{"doc_id": "A", "score": 0.82}, ...], 상위 최대 10개
backend.ppr_search(seeds, k)
# seeds: [{"doc_id": "A", "score": 0.2}, ...], 상위 5문서 균등 확률
# -> {"results": [{"doc_id": "B", "score": 0.18}, ...],
#     "converged": True, "iterations": 24}
backend.experiment_metadata()
# -> 아래 동결 메타데이터
```

실행기는 점수 내림차순·문서 ID 오름차순으로 정렬한다. 백엔드 역시 상위 10개를 자르기 전에 이 동점 규칙을 적용해야 한다. PPR은 전체 그래프에서 계산한 문서 노드의 상위 10개를 반환한다. 시드에 없는 문서도 회수할 수 있어야 한다. 전체 노드 균등 dangling 분포, damping=0.85, float64, L1 차이 < 1e-10, 최대 1,000회는 백엔드의 책임이다. 실행기는 그래프 알고리즘 자체의 적합성을 판정하지 않는다. 미수렴은 실패로 기록하며 벡터 결과로 대체하지 않는다.

개발용 호환 인터페이스 `vector_search(question, candidate_count)`도 지원한다. 이 경우 `vector_search_ms`에 임베딩이 포함되고 `query_embedding_ms`는 null이다. 최종 실행은 단계별 시간 기록을 위해 위의 분리된 인터페이스를 요구한다. 기존 `ppr_search`가 전체 후보를 받았다면 이제 **선택된 균등 시드**를 받도록 어댑터를 수정해야 한다.

## 데이터·설정 동결과 최종 실행

준비된 `id` 형식의 문서, 분리된 질문·정답 파일을 직접 읽고 ID와 질문 유형을 보존한다. 최종 질문 240개와 개발 워밍업 질문은 겹칠 수 없다. `--split final`은 240문항, 5개 개발 워밍업, 3회 측정, k=1·2·5·10과 5개 시드를 검증한다.

먼저 개발 60문항에서 백엔드를 검증한다.

```powershell
py -3 -X utf8 -m integration.run --dataset data/hotpotqa_study --split dev --backend my_backend --retrieval-only
```

최종 동결 전에 백엔드는 다음과 같은 실제 메타데이터를 반환해야 한다. revision에는 다운로드에 사용한 불변 commit 또는 고정 모델 버전을 넣는다. `main`, `master`, `latest`는 허용하지 않는다. `artifacts`는 로컬 모델·그래프·벡터 인덱스·외부 설정 파일 등 실행에 영향을 주는 모든 파일의 경로와 실제 SHA-256이다. 여러 파일로 구성된 모델이면 파일별로 기록한다. 메타데이터에는 API 키 등 비밀을 넣지 않는다.

```python
{
    "synthetic": False,
    "models": [
        {"name": "sentence-transformers/all-MiniLM-L6-v2", "revision": "<실제 고정 commit>"},
        {"name": "en_core_web_sm", "revision": "<실제 설치 버전>"}
    ],
    "settings": {
        "device": "cpu", "query_cache": False,
        "damping": 0.85, "dangling": "uniform_all_nodes",
        "dtype": "float64", "tolerance": 1e-10, "max_iterations": 1000,
        "graph": "document_entity_bipartite", "entity_matching": "normalized_exact"
    },
    "artifacts": {"<로컬 파일의 실제 경로>": "<실제 sha256>"}
}
```

최종 질문을 실행하지 않고 동결 명세를 만든 다음, 동일 설정과 명세로 실행한다. 아래 명령은 실제 백엔드 연결 후 사용한다.

```powershell
py -3 -X utf8 -m integration.run --dataset data/hotpotqa_study --split final --backend my_backend --retrieval-only --freeze-only study-freeze.json
py -3 -X utf8 -m integration.run --dataset data/hotpotqa_study --split final --backend my_backend --retrieval-only --manifest study-freeze.json
```

동결 명세에는 설치된 모든 Python 배포 패키지 버전, Python/플랫폼, 프로젝트 Python 소스와 백엔드 소스 해시, 문서·개발/최종 질문과 정답·데이터 audit 해시, 모델 revision·외부 산출물 해시·검색 설정·난수 시드가 들어간다. 변경이 발견되면 질문 실행 전에 중단한다. 최종 실행 후에도 다시 비교하고 변경 시 `INVALID_RUN.txt`를 남기며 실패한다. 명세 파일은 덮어쓰지 않는다. 객관적인 버그 수정으로 재동결해야 하면 사유와 버전을 남기고 두 검색기 전체를 다시 실행한다.

## 출력

매번 새 실행 폴더를 생성하며 기존 결과는 덮어쓰지 않는다. 기본 폴더는 `results`, 변경은 `--output`이다.

| 파일 | 내용 |
|---|---|
| `config.json` | 입력 해시, 실행 설정, 준비 시간, 동결 명세 사본과 해시, 워밍업 실패 수 |
| `warmup.jsonl` | 개발 워밍업 기록. 본 측정과 분리 |
| `per_query.jsonl` | 질문·방식·반복별 순위, 실행 순서, 시드와 회수율, 유형, k별 품질, 단계별/전체 시간, 상태 |
| `query_summary.jsonl` | 질문·방식별 반복 평균 품질, 성공 시간 중앙값, 성공/실패 횟수와 시간 목록 |
| `summary.csv` | **주 결과**. 전체 질문 및 유형별 k 지표, 질문별 중앙값의 시간 통계, 실패 시도의 별도 시간 통계 |
| `failed_times.jsonl` | 실패한 본 측정 시도의 경과 시간과 상태. 누락 시도에는 관측 시간이 없으며 집계에서 별도 계수 |
| `diagnostic_common_success.csv` | **진단 전용**. 모든 반복에서 두 방식 모두 성공한 공통 질문의 기존 요약 |
| `cases.md` | **진단 전용**. 공통 성공 질문의 최대 k Recall 차이와 순위 |
| `answers.jsonl` | 선택적 답변. `--retrieval-only`이면 빈 파일 |

`summary.csv`의 `query_median_count`는 성공 시간이 있는 질문 수다. `query_median_mean_ms`, `query_median_median_ms`, `query_median_iqr_ms`, `query_median_p95_ms`가 전체 시간 통계다. `failed_attempt_*`는 실패 시도의 분포로 따로 해석한다. k와 유형별 행에서 같은 시간 통계가 반복될 수 있으므로 행을 다시 합산하지 않는다.

일반 JSONL 입력도 지원한다. 문서는 `{"doc_id":"A","text":"원문"}`, 질문은 `{"query_id":"q","question":"질문","gold_doc_ids":["A"],"type":"bridge"}` 형식이다. 별도 개발 질문은 `--warmup-questions`로 지정한다. 단일 k 개발 점검은 `--k 2 --ks 2 --candidate-count 10`처럼 평가 접두 범위도 명시한다. 본실험에는 준비된 `--dataset` 경로를 사용한다. 합성 데모는 질문이 2개뿐이므로 워밍업 5회에 한해 순환 재사용한다.

선택적 `generate_answer(question, context, prompt)`는 모든 검색 측정이 끝난 후 질문·방식별 한 번만 호출한다. 첫 측정의 결과를 쓰며 실패했으면 `retrieval_failed`로 남긴다. 문맥은 `[doc_id] `와 본문 합계 `--context-chars` 이내로 자른다. 답변은 `{"answer":"답변 [A]","citations":["A"]}` 형식이며 인용 ID를 검사한다. 인용 형식 통과는 답변의 사실성을 보증하지 않는다. 오류 메시지 대신 예외 종류만 기록한다.

회귀 테스트는 실패·완전 누락 질문의 0점 반영, 부분 실패, k별 지표, 독립 검색·전체 시간, 균등 시드, 유형별 집계, 순서 재현성, 동결 후 변경 차단을 확인한다. 임시 테스트 백엔드로 240문항×3회×2방식 실행 흐름도 검증한다. 이 테스트는 실제 240문항 모델 평가를 대신하지 않는다.
