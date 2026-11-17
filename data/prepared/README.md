# 한국어·영어 검색 평가 데이터

각 폴더의 `documents.jsonl`은 문서 ID와 문단을, `eval_questions.jsonl`은 질문과 근거 문서 ID 및 문단 인덱스(0부터 시작)를 담는다. 링크가 확보된 경우 `edges.jsonl`에 `source` → `target`을 기록한다. `audit.json`에는 검수 결과와 원본 참조 오류가 있다.

이 브랜치에는 두 링크 파일럿을 포함했다. 전체 HotpotQA·Ko-StrategyQA 가공본과 원본은 로컬 자료이며, 출처와 검수 결과는 [벤치마크 안내](../benchmarks/README.md)에 있다. 팀의 본실험 입력은 [HotpotQA 300문항 표본](../hotpotqa_study/README.md)이다.

| 폴더 | 문서 | 문단 | 평가 질문 | 방향 링크 |
| --- | ---: | ---: | ---: | ---: |
| `ko_tectonics` | 110 | 2,613 | 4 | 846 |
| `ko_strategyqa` | 5,320 | 9,251 | 592 | 미제공 |
| `hotpotqa` | 66,581 | 66,635 | 7,405 | 미수집 |
| `hotpotqa_live_links` | 80 | 80 | 8 | 131 |

- **판 구조론**은 네 질문의 근거 문단과 방향 경로를 검증했다. 벡터 검색과 PPR 모두에 사용할 수 있다.
- **Ko-StrategyQA**는 제목별로 문단을 묶고 원본 문단 ID를 보존했다. 검증 질문의 모든 참조가 유효하다. 학습 구간에서 누락된 질문 ID를 가리키는 두 행은 검수 기록에 남겼다. 현재는 근거 검색 평가에 쓸 수 있다.
- **HotpotQA**는 동일 제목의 서로 다른 문단을 별도 문단으로 보존했다. 범위를 벗어난 근거 문장 번호 한 건은 검수 기록에 남기고 가공본에서는 유효한 문장 번호만 내보냈다. 해당 근거 문서 ID는 문서 단위 평가에 유지했다. `candidate_document_ids`는 원래 질문별 후보를 보존한다. 전체 66,581개 문서를 한꺼번에 검색하면 공식 Distractor 설정과 다른 실험이다.

저장소 루트에서 `python -X utf8 prepare_datasets.py`를 실행하면 로컬 원본에서 가공본을 다시 생성한다. 판 구조론 결과는 `python -X utf8 graphrag_pilot.py --data data/prepared/ko_tectonics`로 확인할 수 있다.

커밋된 파일럿 실행에는 NumPy·SciPy가 필요하다. 기존 환경 설정인 `python -m pip install -r review_pagerank/requirements.txt`를 사용할 수 있다. 인자를 생략한 `python graphrag_pilot.py`도 커밋된 `data/prepared/ko_tectonics`를 사용한다. 원본 재수집 없이 실행 가능하다.

그래프 계산은 `graph_ppr.py`의 `build_graph`와 `personalized_pagerank`를 공유한다. 문서 인덱스는 0부터 연속된 정수이며, 간선은 해당 문서 ID의 방향 링크다. 검색 점수는 문서 인덱스 순서의 유한한 비음수 배열이고 시드 수는 양의 정수다. 정수 점수도 실수로 변환한다. 음수 코사인 유사도는 호출자가 명시적인 비음수 변환 정책을 정한 후 전달해야 한다. dangling node의 확률은 시드 분포로 돌려보내며 미수렴 시 오류를 발생시킨다. `python -m unittest test_graph_ppr -v`로 방향·중복 링크·고립 노드·확률 합·입력 오류·미수렴을 확인한다.

HotpotQA [공식 링크 코퍼스](https://hotpotqa.github.io/wiki-readme.html)는 다운로드 서버 연결이 시간 초과됐다. 압축본을 확보하면 `python -X utf8 prepare_datasets.py --hotpot-only --hotpot-archive <파일경로>`로 문서 집합 내부 링크를 추출할 수 있다. 제목은 대소문자·공백을 정규화해서 맞추며, 정규화 후 대상이 여럿이면 링크를 생략한다. 평가 근거로 링크를 생성하지 않는다.

영어 파일럿은 HotpotQA의 bridge 질문 8개와 대응 문단에 2026년 11월 13일 [영어 위키백과의 페이지 링크](https://www.mediawiki.org/wiki/API:Links)를 붙였다. 문서 80개가 모두 매칭됐다. 2017년 원본 코퍼스와 링크 시점 및 범위가 다르다. `python -X utf8 graphrag_pilot.py --data data/prepared/hotpotqa_live_links`로 80개 문서를 공통 검색 대상으로 실행하면 두 방식 모두 평균 Recall@5 81.25%, 모든 근거를 찾은 질문은 5/8이었다.

문서 본문의 출처는 각 행의 위키백과 URL과 한국어 문서의 판본 URL에 기록했다. 한국어 원문은 위키백과 기여자의 저작물이며 [위키미디어 이용약관](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)의 저작자 표시와 라이선스 조건을 따른다. 영어 질문과 문단은 [HotpotQA](https://hotpotqa.github.io/)에서 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)으로 배포하는 자료다.
