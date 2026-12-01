# PageRank 행렬 저장 구조별 성능 비교

그래프 규모와 밀도에 따라 동일한 PageRank 연산을 **Dense, CSR, CSC**로 수행했을 때 계산 시간과 메모리가 어떻게 달라지는지 연구합니다.

## 연구 질문

> 수학적으로 동일한 PageRank 연산이 Dense, CSR, CSC 자료구조의 차이 때문에 실제 컴퓨터에서 어떤 시간·공간 성능 차이를 보이는가?

세 형식에 동일한 그래프와 초기 점수, 감쇠계수, dangling node 처리 및 종료 조건을 적용합니다. 반복당 계산 시간, 전체 수렴 시간, 행렬 생성 시간과 저장 메모리를 각각 비교합니다.

## 연구 기록

| 자료 | 내용 |
| --- | --- |
| [연구 일정](research-plan.md) | 준비 3주와 본 연구 1주차의 계획 및 체크리스트 |
| [3주차 주간 보고서](reports/week-03.md) | PageRank 구현, 규모·밀도·norm·전환 구간 실험과 측정 결과 |
| [2026-12-01 전체 재측정](reports/week-03-rerun-2026-12-01.md) | 원본 프리셋 재실행, 현재 macOS/M4 측정과 당시 Windows 결과 비교 |
| [재측정 시각화](reports/week-03-rerun-visualization-2026-12-01.html#engine) | 속도·메모리·수렴 결과를 그래프로 비교 |
| [PageRank 벤치마크 코드](../review_pagerank/pagerank_benchmark.py) | 현재 저장소의 Dense·CSR·CSC 비교 코드 |

3주차 보고서의 실험 환경에서는 정점 8,000개, 밀도 1%일 때 CSR·CSC가 Dense보다 반복당 약 58~59배 빨랐습니다. 정점 2,000개에서는 계산 시간의 전환 구간이 밀도 55~65%, 행렬 메모리의 전환 구간이 65~70%였습니다. 측정 조건과 해석 범위는 보고서에 기록했습니다.

## 실행

Python 환경에서 NumPy, SciPy, Numba를 설치하고 저장소 루트에서 실행합니다.

```powershell
python -m pip install -r review_pagerank/requirements.txt
.\review_pagerank\run_benchmark.ps1 -Sizes 100 -Densities 0.01 -Repeats 1 -GraphSamples 1 -BuildRepeats 1 -MaxIterations 1000
```

위 명령은 현재 벤치마크를 간단히 실행하는 예입니다. 3주차에 사용한 [원본 코드·실험 프리셋·테스트·기록 CSV](https://github.com/LhsD235/PageRank_Graph-RAG/tree/5450ee4f2aba4567dfe800b7088eca8db1bacafa/review_pagerank/week-03-originals)는 별도 보관되어 있습니다. 현재 구현의 옵션과 출력은 [구현 README](../review_pagerank/README.md)에 정리되어 있습니다.

Graph-RAG 진행 상황과 역할 분담은 [프로젝트 README](../README.md)에서 확인할 수 있습니다.
