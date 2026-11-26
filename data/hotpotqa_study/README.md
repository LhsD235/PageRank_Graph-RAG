# HotpotQA 개발·평가 데이터

[HotpotQA 원 논문](https://aclanthology.org/D18-1259/)과 [공식 배포본](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/refs%2Fconvert%2Fparquet/distractor/validation)의 영어 Distractor 검증 세트에서 추출했다. 원문·문항의 출처와 라이선스는 HotpotQA 및 원본 영어 위키백과 기여자, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)이다. 원문 제목과 문장 배열을 보존했으며 출처 문서는 제목으로 식별할 수 있다.

- `documents.jsonl`은 300개 질문의 후보 문단을 합친 공통 검색 집합이다. 제목과 원본 문장 배열의 조합이 동일한 문단을 병합했고, SHA-256 값으로 문단 ID를 부여했다. 총 2,973개다.
- `dev_queries.jsonl`은 개발 60개, `final_queries.jsonl`은 최종 평가 240개다. `handoff_queries.jsonl`은 개발 세트의 처음 20개다.
- 각 `*_gold.jsonl`에는 질문 ID, 정답, 근거 문단 ID와 0부터 시작하는 문장 번호가 있다. 검색기와 그래프에는 문서 및 질문 파일만 전달하고 채점할 때 근거 파일을 읽는다.
- `audit.json`에는 입력 파일의 해시와 검수 결과가 있다.

질문은 `SHA256("42:" + question_id)` 순으로 정렬해 처음 300개를 사용했다. 동일한 Distractor 후보를 모은 2,973문단 검색 실험이며, 전체 Wikipedia를 검색하는 FullWiki 설정과는 범위가 다르다.

## 재생성과 채점

`validation.jsonl`은 공식 Parquet를 각 행의 중첩 필드와 열 순서를 보존해 JSONL로 변환한 파일이다. 동일한 필드 구조를 사용하면 아래 명령으로 표본을 다시 생성할 수 있다.

```powershell
python -X utf8 prepare_hotpot_study.py path/to/validation.jsonl
python -X utf8 evaluate_hotpot_retrieval.py data/hotpotqa_study path/to/rankings.jsonl --split dev
```

검색 결과는 질의마다 `{"id":"질문 ID","ranked_document_ids":["문단 ID","문단 ID"]}` 형식의 한 행으로 전달한다. 채점기는 k=1·2·5·10에서 Recall, Precision 및 모든 근거 회수율을 질의별로 계산해 평균하고 질문 유형별 결과도 출력한다. 검색 결과가 누락된 질문의 지표는 0으로 집계한다.

## MiniLM 벡터 검색 실행

이 명령은 `Hyeonseop`의 ONNX 인계 검증 경로를 실행한다. 팀 본실험 재현에는 `main`의 동결된 PyTorch 백엔드를 사용한다. 두 구현의 차이와 비교 절차는 [MiniLM 검색 구현 비교](../../docs/minilm-runtime-comparison.md)에 있다.

저장소 루트에서 다음 명령으로 인계용 20문항의 벡터 검색 순위를 생성하고 채점한다.

```powershell
python -m pip install -r requirements-retrieval.txt
python -X utf8 minilm_retrieval.py data/hotpotqa_study results/minilm_handoff_rankings.jsonl --split handoff
python -X utf8 evaluate_hotpot_retrieval.py data/hotpotqa_study results/minilm_handoff_rankings.jsonl --split handoff
```

최초 실행에 공식 MiniLM ONNX 모델과 토크나이저를 받는다. 모델 리비전은 `minilm_retrieval.py`에 고정했다. 입력을 WordPiece 254개씩 나눠 각 창에서 패딩을 제외한 평균 벡터를 구한다. 창별 실제 토큰 수로 가중 평균 후 L2 정규화한다. 코사인 유사도로 상위 10개를 정렬하며 동점은 문서 ID 오름차순이다.

통합 백엔드는 문서마다 `doc_id`와 `text`를 갖는 목록으로 `MiniLMSearch(documents)`를 생성하고, 객체의 `vector_search(question, candidate_count)`를 호출할 수 있다. 반환값은 순위 순서의 `[{"doc_id": "...", "score": 0.82}, ...]`다. CLI는 결과를 독립 채점기가 읽는 형식으로 저장한다.
