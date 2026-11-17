# 통합·평가 실행기

표준 라이브러리만 사용한다. 현재 제공되는 검색과 답변은 **합성 데모**이며 실제 벡터 검색·PPR·LLM이 아니다. 실제 평가는 1·2번의 데이터와 검색기를 아래 인터페이스에 연결한 후 수행한다.

```sh
python3 -m integration.run --demo
python3 -m unittest discover -s integration -p 'test_*.py'
```

프로젝트 루트에서 실행한다. 데모는 기본적으로 워밍업 1회, 측정 5회, k=2, 후보 3개다. `--warmup 0 --repeats 2` 등으로 바꿀 수 있다. 출력되는 경로의 새 실행 폴더에 `config.json`, `per_query.jsonl`, `answers.jsonl`, `summary.csv`, `cases.md`가 생성된다. 이전 폴더는 덮어쓰지 않는다. `--output`으로 상위 폴더를 바꾼다.

## 실제 검색기 연결

```sh
python3 -m integration.run --documents data/documents.jsonl --questions data/questions.jsonl \
  --backend my_backend --k 5 --candidate-count 20 --warmup 1 --repeats 5 --context-chars 4000
```

`my_backend`는 Python import 경로이며 `create_backend(documents)`를 정의한다. 반환 객체는 다음 메서드를 제공한다. 모델과 그래프는 팩토리에서 미리 준비한다. 이 과정의 비용은 검색 시간에 포함되지 않는다.

```python
def create_backend(documents):
    # documents: 문서 JSON 객체의 리스트. 그래프와 모델은 별도로 준비.
    return backend

backend.vector_search(question, candidate_count)
# -> [{"doc_id": "문서A", "score": 0.82}, ...]
backend.ppr_search(candidates, k)
# -> {"results": [{"doc_id": "문서B", "score": 0.18}, ...],
#     "converged": True, "iterations": 24}
backend.generate_answer(question, context, prompt)  # 선택 사항
# -> {"answer": "답변 [문서A]", "citations": ["문서A"]}
```

검색 결과는 순위 순서대로, 최대 요청 개수만 반환한다. 각 ID는 문서 목록에 있어야 하며 점수는 유한한 숫자여야 한다. 후보는 벡터 검색마다 한 번 계산하고 그대로 PPR에 전달한다. PPR은 그래프 밖 후보를 조용히 버리지 말고 오류를 발생시켜야 한다. 검색기에서 문단을 문서 단위로 집계하고 동점 순서를 고정해야 한다. 구현체에서 시드 변환, dangling node, 모델 및 그래프 버전, 라이브러리와 캐시 정책을 별도로 기록한다. 실행기는 그 정책이나 실제 그래프 링크를 검증하지 않는다.

문서 JSONL의 각 줄은 `{"doc_id":"문서A","title":"제목","text":"원문"}`, 질문 JSONL은 `{"query_id":"질문1","question":"질문?","gold_doc_ids":["문서A"]}` 형식이다. `title`은 선택 사항이며 ID는 문자열, 양 끝 공백·줄바꿈·대괄호가 없어야 한다. 문서와 질문 각각의 ID는 유일해야 하고 정답 ID는 문서에 있어야 한다. 정답이 없는 질문은 빈 리스트로 표시하고 Recall에서 제외한다. 검색과 답변 호출에는 정답 ID를 전달하지 않는다.

선택 사항인 답변 함수의 `context`는 순위 순서의 `[{"doc_id": ..., "text": ...}]`이며, `prompt`는 두 방식에 동일하다. 각 문서의 `[doc_id] ` 접두사와 본문을 합친 문자 수가 `--context-chars`를 넘지 않도록 본문을 자른다. 결과에는 실제 전달된 본문이 기록된다. 답변 안 `[doc_id]` 표기와 `citations` 목록이 일치하고 모두 전달된 문맥에 있어야 한다. 출처가 없거나 잘못되거나 생성에 실패해도 검색 결과는 유지된다. 출처 ID 검사는 답변의 사실성을 보증하지 않으므로 원문을 직접 확인해야 한다. API 키는 백엔드가 안전하게 관리하고 입력·출력·설정에 넣지 않는다.

## 본실험에 사용하기 전

이 실행기는 연결·기록을 검증하는 도구다. 현재 README의 본실험 규약을 전부 구현한 최종 채점기가 아니다.

- 입력은 `doc_id/text`와 `query_id/gold_doc_ids` 형식이다. 데이터 브랜치의 `id/paragraphs` 파일럿 및 분리된 HotpotQA 질문·정답 파일을 바로 읽지 못한다. 실제 검색기를 연결할 때 ID를 보존하는 변환과 `create_backend` 구현이 필요하다.
- 현재 요약은 두 방식이 모든 반복에 성공한 공통 질문만 비교한다. 연구 계획의 실패 질문 품질 0 집계와 다르므로 이 요약을 최종 품질표로 쓰지 않는다. HotpotQA의 `evaluate_hotpot_retrieval.py`는 질문 전체를 기준으로 누락 검색 결과를 0점 처리한다.
- 현재는 고정 순서, 단일 k, 기본 측정 5회다. 연구 계획의 방법 순서 섞기, k=1·2·5·10, 3회 측정과 시간 분포 통계는 별도 구현이 필요하다.
- 문서 링크 파일럿의 점수 비례 시드·시드 분포로 dangling 재분배는 README의 본실험 균등 5문서 시드·전체 노드 균등 dangling 분포와 다르다. 백엔드에서 연구 규약을 명시적으로 구현해야 한다.

LLM은 선택 사항이다. 데모 출력의 인용 형식 통과는 실제 답변의 사실성이나 본실험 완료를 뜻하지 않는다.

## 해석과 제한

`per_query.jsonl`은 질문·방식·반복별 순위, 점수, 상태, Recall, 시간을 기록한다. 중복 ID는 순서를 유지해 제거한 뒤 Top-k를 채점한다. 벡터 호출 시간은 질문 임베딩과 후보 검색을 분리할 수 없으므로 `vector_search_ms`에 묶어 기록하며 `query_embedding_ms`는 null이다. 결과 검증 시간은 포함되고 원문 로딩, Recall 계산, 답변 생성 및 파일 쓰기는 제외된다. PPR 총시간에는 공유 벡터 시간과 PPR 시간이 모두 포함된다. 준비 비용과 생성 비용은 각각 검색 시간 밖이며 생성 시간은 `answers.jsonl`에 있다.

PPR 미수렴 시 임시 순위는 저장하지만 Recall을 계산하지 않는다. 빈 정답, 실패 또는 두 방식 중 어느 하나라도 반복이 빠진 질문은 주 비교에서 제외한다. `summary.csv`는 이 공통 유효 질문들의 질문별 반복 Recall 평균과 반복 검색시간 중앙값을 다시 질문 간 평균한 값, 전체 질문 수와 성공·실패 질문/시도 수를 담는다. 공통 집합이 비면 평균은 빈칸이다. 워밍업 실패는 `config.json`의 `warmup_failed_attempts`에 기록한다. 실행 오류는 비밀이 포함될 수 있어 메시지 대신 예외 종류만 기록한다.

`cases.md`는 공통 유효 질문의 평균 Recall 차이와 반복별 순위를 나열한다. 방향 링크 데이터는 이 실행기에 없으므로 원인 해석은 팀이 원문과 그래프를 대조해야 한다. 입력 SHA-256, 실행 옵션, Python과 플랫폼 정보는 `config.json`에 저장되지만 백엔드의 외부 모델·그래프·환경 버전 및 무작위 시드 기록은 사용자의 책임이다.

답변 생성은 검색 반복 측정이 끝난 뒤 질문·방식별 한 번만 수행한다. 첫 측정(`repeat_index=0`)의 검색 결과를 사용하며 첫 측정이 실패하면 해당 답변은 `retrieval_failed`로 남긴다. `--repeats`는 검색 측정 횟수만 바꾸고 LLM 호출 수를 늘리지 않는다. 기본 데모는 검색 기록 20개와 답변 기록 4개를 저장한다.
