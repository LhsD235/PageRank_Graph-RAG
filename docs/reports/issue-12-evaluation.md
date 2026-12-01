# 이슈 #12 최종 평가 분석·제출물 초안

작성: 2026-11-28

[검색 품질과 검색 시간 그래프로 보기](./week-03-rerun-visualization-2026-12-01.html#rag-results) · [별도 Luna 답변 생성 20문항 파일럿](./luna-hotpotqa-pilot-2026-12-01.md)

기준 코드: `main` `72afcf520c4b17253c692bdd9ad4c0dfe65ff221` (PR #13 병합 후)

원시 자료: [이슈 #14 공유 릴리스](https://github.com/LhsD235/PageRank_Graph-RAG/releases/tag/pr9-final-240-artifacts-20261123)

2026-11-30 검토: 최신 `main` `f48cabea609eee5124ed25f1d709f99f0e240140`을 반영했다. 위 기준 코드는 최종 평가 당시 보고서의 기준이며 최신 코드에서 평가를 다시 실행했다는 뜻은 아니다.

## 자료 확보와 검증

최종 실행 원본은 #14에서 공유한 `pr9-final-240-20261123-163933-b7ca0b60.zip`에서 확인했다. 저장소에 압축을 풀거나 원본 평가를 재실행하지 않고 `/tmp`에서 분석했다. ZIP의 SHA-256은 이슈 댓글에 기록된 `f7aa99e80d46d0888b4358195e931350d8564af934605c667fc3b240365eeca2`와 일치했고, 묶음의 `python3 verify_bundle.py`는 **해시 일치, 240개 질문, 1,440회 시도, 누락·중복·실패 없음**을 반환했다. `failed_times.jsonl`과 `answers.jsonl`이 0바이트인 것은 각각 실패가 없고 retrieval-only 실행이기 때문임을 묶음 README와 설정에서 확인했다.

`config.json`과 `results/study-freeze.json`은 사용된 설정을 고정한다: HotpotQA 공통 2,973문단, MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, spaCy `en_core_web_sm` 3.8.0, CPU, α=0.85, 전체 노드 균등 dangling 분배, 시드 5개, k=1/2/5/10, 방식별 3회. 설정상 PPR 시간에는 질문 임베딩·벡터 검색·시드 선정·PPR·정렬을 포함하고 구축·채점·파일 쓰기는 제외한다.

추가 독립 검토에서 1,440개 기록 각각의 정답 ID를 동봉 정답과 대조하고, 순위에서 k별 Recall·Precision·전체 근거 회수 여부를 다시 계산해 기록값과 비교했다. 질문 유형별 개선·동일·악화 수, 시드 분포와 아래 두 사례의 문서 순위도 일치했다.

PR #13은 MiniLM ONNX/PyTorch 20개 인계 질문의 런타임 동등성 검증이며, 이슈 #12의 최종 240문항 분석을 대신하지 않는다. 최종 240문항 분석은 동결 기록의 사후 집계이고 다시 실행하지 않았다. 별도의 3주차 Dense·CSR·CSC 성능 실험 전체 재측정은 [재측정 보고서](./week-03-rerun-2026-12-01.md)에 기록했다.

## 보고 지표 재계산

각 질문·방식의 세 반복에서 기록된 k별 Recall/Precision/전체 근거 회수 여부를 확인했다. 공개 `summary.csv`의 k별 전체 집계는 원시 기록과 정답에서 재계산한 값과 일치한다.

| k | Vector Recall | PPR Recall | 차이 (PPR−Vector) | Vector Precision | PPR Precision | 전체 근거 회수율 (Vector / PPR) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3958 | 0.1458 | -0.2500 | 0.7917 | 0.2917 | 0.0000 / 0.0000 |
| 2 | 0.5792 | 0.2812 | -0.2980 | 0.5792 | 0.2812 | 0.2708 / 0.0625 |
| 5 | 0.7375 | 0.7375 | 0.0000 | 0.2950 | 0.2950 | 0.5208 / 0.5208 |
| 10 | 0.8479 | 0.8625 | +0.0146 | 0.1696 | 0.1725 | 0.7042 / 0.7500 |

### 질문 단위 변화

각 질문에서 세 반복의 Recall을 방식별 평균한 다음 PPR과 Vector를 짝지어 비교했다. 유형은 bridge 184개, comparison 56개다.

| k | PPR 개선 | 동일 | PPR 악화 | bridge 개선 / 동일 / 악화 | comparison 개선 / 동일 / 악화 |
|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 106 | 127 | 6 / 81 / 97 | 1 / 25 / 30 |
| 2 | 16 | 88 | 136 | 14 / 73 / 97 | 2 / 15 / 39 |
| 5 | 0 | 240 | 0 | 0 / 184 / 0 | 0 / 56 / 0 |
| 10 | 34 | 180 | 26 | 34 / 127 / 23 | 0 / 53 / 3 |

k=10의 평균 Recall 차이는 작지만 질문 단위로는 개선 34개와 악화 26개가 함께 있다. k=1·2는 악화 질문이 개선보다 많고, k=5는 모든 질문의 Recall이 같았다. 따라서 평균만으로 PPR의 일반적 우위를 주장할 수 없다. Comparison 56문항에서는 k=10 개선이 없었고 3문항에서 악화했다.

### 시드 Recall

Vector 상위 5개를 시드로 삼았을 때 평균 seed recall은 0.7375였다. 질문별로 정답 근거 2개 중 2개를 시드에서 찾은 질문은 125개, 1개는 104개, 0개는 11개였다. 시드 선정은 두 방법 비교의 공통 출발점이므로 이 분포를 PPR의 최종 성능으로 해석하지 않는다.

### 그림 1. k별 평균 Recall

```mermaid
xychart-beta
    x-axis "k" [1, 2, 5, 10]
    y-axis "Mean Recall" 0 --> 1
    line [0.3958, 0.5792, 0.7375, 0.8479]
    line [0.1458, 0.2812, 0.7375, 0.8625]
```

첫 번째 선은 Vector, 두 번째 선은 PPR이다.

## 대표 질문 사례

### 개선 사례 — k=10에서 PPR +0.5

질문 **“Sebastian Gutierrez is known for writing the screenplay for the 2003 film directed by whom?”** (bridge, 정답: Mathieu Kassovitz). 근거는 `Sebastian Gutierrez`와 `Gothika` 두 문서다.

| 방식 | 순위 1 | 순위 2 | 다른 정답 근거 순위 | k=1 Recall | k=10 Recall |
|---|---|---|---:|---:|---:|
| Vector | Sebastian Gutierrez (근거) | The Short Life of José Antonio Gutierrez | Gothika 미포함 | 0.5 | 0.5 |
| PPR | Juarez (film) | Sebastian Gutierrez (근거) | Gothika 6위 | 0.0 | 1.0 |

PPR은 10위 안에서 두 근거 문서를 모두 회수했지만, 첫 번째 정답 근거는 Vector보다 낮게 순위화했다. 이 사례는 k에 따라 비교 결론이 달라지는 것을 보여준다.

### 악화 사례 — k=10에서 PPR −1.0

질문 **“What was the other name of the textile mill on which The Mill was based on?”** (bridge, 정답: Styal Mill). 정답 근거는 `The Mill (TV series)`와 `Quarry Bank Mill`이다.

| 방식 | 초기 순위 결과 | 정답 근거 순위 | k=10 Recall |
|---|---|---:|---:|
| Vector | 1 Dyerville Mill, 2 Erwin Mill, 3 Textile Mill, Chadderton, … | The Mill 6위, Quarry Bank Mill 7위 | 1.0 |
| PPR | 1 Textile Mill, Chadderton, 2 Wilkes Hosiery Mills, 3 Dyerville Mill, … | 두 문서 모두 10위 밖 | 0.0 |

두 예시는 결과 순위와 문서 제목만 비교했다. 질문별 그래프 연결·개체 전파가 원인이라는 주장은 하지 않는다.

## 시간 및 해석 범위

질문별 성공 3회 시간의 중앙값을 질문 간 집계한 값이다.

| 방식 | 평균 (ms) | 중앙값 (ms) | IQR (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| Vector | 12.28 | 11.90 | 2.78 | 16.33 |
| PPR | 46.30 | 46.37 | 8.88 | 57.47 |

보고된 평균 검색 시간 기준 PPR은 약 3.77배 길다. 이는 해당 Windows CPU 실행 환경의 검색 지연이며 다른 하드웨어를 대표하지 않는다. 실험은 retrieval-only로 답변 생성 및 공식 HotpotQA QA 점수를 측정하지 않았다. 대상은 HotpotQA 일부의 공통 후보 문단에서 지원 근거 문서를 회수하는 검색 평가다.

별도의 [2026-11-28 메모리 진단](../memory-measurement-2026-11-28.md)에서는 CSR 배열이 0.989 MiB, warm 실행의 프로세스 생애 최고 working set 중앙값이 Vector 605.000 MiB, PPR 604.492 MiB였다. 이는 최종 평가 당시의 메모리를 소급한 값이 아니다. Vector도 그래프를 보유하므로 두 값을 차감해 PPR만의 추가 메모리라고 해석할 수 없다.

## 논문 초안 (잠정)

### 제목

**HotpotQA 공통 문단 집합에서 벡터 검색과 PageRank 기반 검색 비교: 최종 240문항 평가**

### 초록

HotpotQA에서 구성한 2,973개 공통 문단과 최종 240개 질문에서 벡터 검색과 PageRank 기반 검색(PPR)을 비교했다. 각 방식은 질문별 세 번 실행되었고 원시 기록에서 1,440회 시도의 누락·중복·실패가 없음을 확인했다. 평균 Recall은 k=1에서 Vector 0.3958, PPR 0.1458; k=2에서 0.5792, 0.2812; k=5에서 모두 0.7375; k=10에서 0.8479, 0.8625였다. 질문 단위 비교에서 PPR은 k=1에서 7개 개선·106개 동일·127개 악화, k=2에서 16·88·136, k=5에서 전 질문 동일, k=10에서 34·180·26이었다. 질문별 3회 중앙값의 평균 검색시간은 Vector 12.28 ms, PPR 46.30 ms였다. 이 결과는 낮은 k에서 Vector의 높은 근거 회수와 PPR의 더 긴 검색 시간, k=10에서 PPR의 소폭 높은 평균 Recall을 함께 보여준다. 본 평가는 공통 문단 검색의 검색 지표이며 공식 HotpotQA 답변 점수는 아니다. 질문별 개선과 악화가 함께 있어 PPR의 보편적 우위를 뒷받침하지 않는다.

### 결과·결론 초안

평균 Recall에서 Vector는 k=1·2에서 높고 k=5는 동률이며, PPR은 k=10에서 0.0146 높았다. 질문 단위 결과도 이 차이가 모든 질문에 동일하게 적용되지 않음을 보여준다. PPR은 k=10에서 34개 질문의 Recall을 높였고 26개에서 낮췄으며, 비교 유형 질문 56개 중 개선은 없었다. 전체 근거 회수율도 k=10에서 Vector 0.7042, PPR 0.7500으로 PPR이 높았지만 평균 검색 시간은 약 3.77배 길었다. 따라서 본 결과는 특정 k에서의 상충을 나타내며 PPR의 전반적 우위나 개별 차이의 그래프 원인을 결론 내리지 않는다.

## 발표 초안 (4장 구성)

1. **질문과 범위** — 공통 2,973문단·240개 질문, 지원 근거 검색 평가이며 공식 QA 점수 아님.
2. **k별 성능과 분포** — 평균 Recall 그림 및 개선/동일/악화 표. Vector는 k=1·2에서 높고 k=5 동률, k=10은 PPR의 평균 +0.0146.
3. **질문 사례** — Sebastian Gutierrez/Gothika 개선 사례와 The Mill/Quarry Bank Mill 악화 사례. 그래프 원인 설명은 유보.
4. **비용과 한계** — Vector 12.28 ms, PPR 46.30 ms; 한정된 공통 문단 평가이며 새 데이터·하드웨어로 일반화하지 않음.

## 기존 PageRank 원본 테스트 6개 재현

원본은 2026-12-01 [커밋 `5450ee4`](https://github.com/LhsD235/PageRank_Graph-RAG/tree/5450ee4f2aba4567dfe800b7088eca8db1bacafa/review_pagerank/week-03-originals)에 보관되었다. 이 커밋의 분리된 작업 트리에서 `python3 -m unittest -v test_pagerank`를 실행해 **6개 테스트 모두 통과**했다 (Python 3.13.5, NumPy 2.2.6, SciPy 1.17.1, Numba 0.61.2). 규모·밀도·Crossover 요약값과 Norm 표의 반복 수·기준 L1 오차를 보관된 CSV와 대조했으며 보고서의 반올림 값과 일치했다.

2026-12-01에는 원본 프리셋대로 규모·밀도·Norm·전환 구간도 모두 다시 실행했다. 현재 환경의 상세 결과와 과거 Windows 실행과의 비교는 [전체 재측정 보고서](./week-03-rerun-2026-12-01.md)를 참조한다. 새 macOS/M4 측정은 과거 Python 3.12.14·SciPy 1.15.3·Windows 결과를 대체하지 않는다.

## 재현 자료와 남은 제출 작업

- 보존된 원본, freeze manifest, 데이터, 당시 소스 및 아티팩트는 [#14 공유 릴리스](https://github.com/LhsD235/PageRank_Graph-RAG/releases/tag/pr9-final-240-artifacts-20261123)에서 저장소 접근 권한으로 받을 수 있다.
- 보고서 표·그림·사례와 논문/발표 초안은 이 파일에 정리했다. 원시 실행 폴더는 `.gitignore` 대상이므로 저장소에 복사하지 않았다.
- 위 논문과 발표 텍스트는 제출 전 팀 저자 검토 및 형식·인용 확인이 필요한 초안이다.
