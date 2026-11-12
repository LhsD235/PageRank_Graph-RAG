# PageRank 행렬 저장 구조별 성능 비교

그래프 규모와 밀도에 따라 동일한 PageRank 연산을 **Dense, CSR, CSC**로 수행했을 때 계산 시간과 메모리가 어떻게 달라지는지 연구합니다.

## 연구 질문

> 수학적으로 동일한 PageRank 연산이 Dense, CSR, CSC 자료구조의 차이 때문에 실제 컴퓨터에서 어떤 시간·공간 성능 차이를 보이는가?

세 형식에 동일한 그래프와 초기 점수, 감쇠계수, dangling node 처리 및 종료 조건을 적용합니다. 반복당 계산 시간, 전체 수렴 시간, 행렬 생성 시간과 저장 메모리를 각각 비교합니다.

## 연구 기록

| 자료 | 내용 |
| --- | --- |
| [연구 일정](docs/research-plan.md) | 준비 3주와 본 연구 1주차의 계획 및 체크리스트 |
| [3주차 주간 보고서](docs/reports/week-03.md) | PageRank 구현, 규모·밀도·norm·전환 구간 실험과 측정 결과 |
| [PageRank 벤치마크 코드](review_pagerank/pagerank_benchmark.py) | 현재 작업 폴더의 Dense·CSR·CSC 비교 코드 |

3주차 보고서의 실험 환경에서는 정점 8,000개, 밀도 1%일 때 CSR·CSC가 Dense보다 반복당 약 58~59배 빨랐습니다. 정점 2,000개에서는 계산 시간의 전환 구간이 밀도 55~65%, 행렬 메모리의 전환 구간이 65~70%였습니다. 측정 조건과 해석 범위는 보고서에 기록했습니다.

## 실행

Python 환경에서 NumPy, SciPy, Numba를 설치하고 저장소 루트에서 실행합니다.

```powershell
python -m pip install numpy scipy numba
python review_pagerank/pagerank_benchmark.py --sizes 100 --densities 0.01 --repeats 1 --graph-samples 1 --build-repeats 1
```

현재 코드에는 보고서의 최신 실험 스크립트, 테스트 파일, 원본 CSV가 포함되어 있지 않습니다. 위 명령은 현재 벤치마크를 간단히 실행하는 예입니다. 보고서와 같은 조건으로 결과를 재현하려면 보고서에서 사용한 최신 코드와 실행 자료가 필요합니다.

## 4인 협업

| 담당 | 작업 |
| --- | --- |
| 선형대수·검증 | 전이행렬과 수렴식 정리, 작은 그래프 손계산 및 결과 검증 |
| 그래프·저장 형식 | 동일 그래프 생성, Dense·CSR·CSC 변환과 메모리 측정 |
| PageRank·벤치마크 | 반복 커널, 수렴 조건, 실행 시간 측정과 재현성 관리 |
| 결과 분석·문서 | CSV 집계, 규모·밀도별 비교와 주간 보고서 관리 |

변경은 작업 브랜치에서 진행하고 Pull Request로 공유합니다. 실험 결과에는 실행 명령, 환경, 그래프 조건을 함께 기록합니다.
