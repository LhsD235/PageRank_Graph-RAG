# PageRank: 저장 방식과 수렴 기준 실험

## 실험 구성

본 실험(main)은 규모 × 밀도 × Dense/CSR/CSC를 비교합니다. Fixed는 고정 반복 횟수의 계산 비용을, Converged는 L1 변화량이 tolerance보다 작아질 때까지의 총시간을 측정합니다. 심화 실험(norm)은 같은 그래프에서 L1, L2, L∞ 종료조건과 tolerance를 변화시킵니다. both는 두 실험을 함께 실행합니다.

공통 통제변수는 동일한 COO 간선/가중치, 균등 초기벡터, damping(기본 0.85), float64, 단일 스레드 Numba 계산입니다. 행은 출발, 열은 도착 정점입니다. Dense는 전치 행렬을 연속 저장하여 pull로 계산하고, CSR은 push, CSC는 pull을 사용합니다. 따라서 결과는 이 구현 및 접근 방식에 대한 비교이며 모든 라이브러리나 병렬 구현으로 일반화할 수 없습니다.

그래프는 self-loop가 없는 균등 무작위 방향 그래프입니다. 가능한 간선 수는 N(N-1), 실제 간선 수는 round(N(N-1)×밀도)입니다. 조건마다 GraphSamples개의 다른 seed를 사용합니다. seed는 기본 Seed·N·밀도·표본 번호로 결정되므로 실험 목록이나 순서를 바꿔도 같은 조건이면 같은 그래프를 생성합니다. COO는 공통 입력이며 비교 대상이 아닙니다.

## 실행

프로젝트 루트의 PowerShell에서 실행합니다.

권장 최종 실험 계획은 전용 스크립트로 실행합니다.

```powershell
# 1) 규모: 밀도 1%, N=500,1000,2000,4000,8000
.\outputs\run_study_plan.ps1 -Study Scale

# 2) 밀도: N=2000, 0.1%,1%,5%,10%,20%,40%,60%,80%
.\outputs\run_study_plan.ps1 -Study Density

# 3) norm: N=2000, 밀도 0.1%,10%,60%
.\outputs\run_study_plan.ps1 -Study Norm

# 위 세 실험을 순서대로 모두 실행
.\outputs\run_study_plan.ps1 -Study All
```

밀도 실험에서 전환 구간을 확인한 후 60~80%를 5% 간격으로 측정합니다.

```powershell
.\outputs\run_study_plan.ps1 -Study Crossover
```

각 결과는 `outputs/results/scale`, `density`, `norm`, `crossover` 아래의 실행 시각별 폴더에 저장됩니다. 전용 스크립트의 기본값은 Repeats=3, GraphSamples=3, BuildRepeats=3, FixedIterations=20, MaxIterations=1000입니다. 필요하면 같은 이름의 PowerShell 옵션으로 바꿀 수 있습니다.

```powershell
.\outputs\run_benchmark.ps1 -Experiment main -Sizes "2000,4000,6000,8000" -Densities "0.001,0.01,0.1,0.5" -Repeats 3 -GraphSamples 3 -BuildRepeats 3
```

심화 실험:

```powershell
.\outputs\run_benchmark.ps1 -Experiment norm -Sizes "500,1000,2000" -Densities "0.001,0.01,0.1" -Norms "l1,l2,linf" -Tolerances "1e-4,1e-6,1e-8,1e-10" -MaxIterations 1000 -Repeats 3 -GraphSamples 3 -TopK 10
```

빠른 확인:

```powershell
.\outputs\run_benchmark.ps1 -Experiment both -Sizes "20,40" -Densities "0,0.1,1" -Tolerances "1e-4,1e-8" -Repeats 3 -GraphSamples 2 -BuildRepeats 1 -TopK 5
```

공통 tolerance 한 개는 -Tolerance 1e-8로 지정합니다. -Tolerances 목록은 심화 실험에만 적용되며, 생략하면 -Tolerance를 사용합니다. 본 실험은 언제나 L1과 -Tolerance를 사용합니다. -Damping, -TopK, -ReferenceTolerance, -ReferenceMaxIterations, -OutputDir, -DetailedOutput도 지정할 수 있습니다. 기본 FixedIterations=20, MaxIterations=100, Repeats=5, GraphSamples=3, BuildRepeats=3, Seed=7입니다.

Dense 기본 제한은 512 MiB, 전체 추정 제한은 8192 MiB입니다. -MaxDenseMiB와 -MaxEstimatedMiB로 변경할 수 있습니다. 초과 조건은 건너뜁니다. 전체 추정은 COO/세 표현/변환 임시 공간을 고려한 보수적 추정이며 실제 프로세스 peak 측정은 아닙니다.

Python 직접 실행도 가능합니다.

```powershell
.\work\pagerank-venv\Scripts\python.exe .\outputs\pagerank_benchmark.py --experiment norm --sizes "100,200" --densities "0.01,0.1" --tolerances "1e-4,1e-8"
```

## 측정 방법

각 case에서 최초 컴파일과 워밍업을 제외합니다. 형식 실행 순서와 norm/tolerance case 순서를 무작위화합니다. 같은 그래프의 Repeats번 실행에서 중앙값/Q1/Q3/min/max를 저장하고, 형식 생성도 BuildRepeats번 측정합니다. 두 반복 수는 양의 홀수여야 합니다. 타이머에는 함수 호출, rank 초기화와 결과 반환이 포함됩니다. Fixed는 residual 계산을 생략합니다. Converged 시간에는 종료 norm 계산 비용이 포함됩니다.

요약 CSV는 각 그래프의 중앙값을 다시 그래프 표본 간 중앙값/Q1/Q3/min/max로 집계합니다. 상세 CSV의 IQR은 같은 그래프의 실행 변동, 요약 IQR은 서로 다른 그래프의 변동입니다. Winner는 가장 빠른 형식과 IQR이 겹치면 Tie입니다. 이는 신뢰구간이나 유의성 검정이 아닙니다.

## 수렴과 기준 벡터

종료 residual은 연속 반복의 차이 Δ = next_rank - rank에 대해 계산합니다.

- L1: sum(abs(Δ))
- L2: sqrt(sum(Δ²))
- L∞: max(abs(Δ))

residual < tolerance이면 convergence_reached=True입니다. 최대 반복에서 멈추면 False입니다. Fixed에는 종료 residual/norm/tolerance/수렴 여부를 공란으로 남깁니다.

각 그래프의 기준 벡터는 독립적인 SciPy sparse matrix-vector 곱으로 계산합니다. L1, 기본 tolerance=1e-14, 최대 10000회를 사용하며, reference 계산/검증/정렬 비용은 실험 타이머에서 제외합니다. 기준 tolerance는 모든 실험 tolerance보다 엄격해야 합니다. 기준은 수치 근사이며 정확한 해 자체가 아닙니다.

reference_converged=False면 accuracy_valid=False로 기록하고 기준 오차/순위 지표를 공란으로 저장합니다. reference 조건, 반복 횟수, residual은 모두 상세 CSV에 기록됩니다. 실험 계산 자체가 최대 반복에 도달한 경우 기준 오차는 관측값으로 저장하지만 수렴 성공으로 해석하면 안 됩니다.

## 출력과 지표

매 실행마다 outputs/results 아래 날짜·시간·마이크로초가 포함된 새 폴더를 생성합니다. -OutputDir는 그 상위 폴더를 바꿉니다. 기존 결과 파일은 덮어쓰지 않습니다.

- main_details.csv / main_summary.csv: 본 실험 상세/형식별 가로 요약
- norm_details.csv / norm_summary.csv: 심화 실험 상세/형식별 가로 요약
- settings.json: 설정, Python/NumPy/SciPy/Numba 버전과 플랫폼

상세 CSV에는 조건/seed, 실행시간 통계, 반복 횟수, 생성시간 통계, 행렬 배열 메모리, 종료 residual, 수렴 여부를 저장합니다. memory_bytes는 핵심 행렬 배열 합이며 전체 프로세스 RAM이 아닙니다.

최종 정확도는 reference_error_l1/l2/linf로 저장합니다. 이 값은 기준 벡터와의 차이이며 종료 residual과 구분해야 합니다. format_max_error는 같은 case의 Dense 결과와의 최대 차이입니다. rank_sum, rank_min, negative_count, rank_finite도 확인합니다. 요약 accuracy_valid_count는 유효 기준을 가진 표본 수입니다.

Top-k 일치율은 기준 Top-k와 실험 Top-k 집합의 교집합 크기 / k입니다. 요청 k가 N보다 크면 N을 사용하고 requested/effective 값을 기록합니다. 점수 내림차순으로 정렬하며 정확한 동점은 정점 ID 오름차순으로 처리합니다. reference_top_k_gap은 기준 k위와 k+1위 점수 차이입니다. 값이 매우 작으면 미세한 수치 차이만으로 Top-k가 바뀔 수 있습니다.

Spearman은 실제 점수의 순위 상관계수로 정확한 동점에 평균 순위를 부여합니다. 상수 벡터에서는 정의되지 않으므로 공란입니다. 거의 같은 점수를 임의로 반올림하거나 동점으로 묶지 않습니다. 균등 점수에서는 Top-k 일치율 1이 의미 있는 검색 안정성을 보장하지 않습니다.

## 분석 순서

심화 실험 터미널 표는 크기/밀도별로 분리하고, 같은 tolerance의 L1/L2/L∞를 나란히 배치합니다. Dense/CSR/CSC 시간은 가로 열로 비교합니다. 반복 수·기준 오차·Top-k는 명시적으로 CSR 대표값이며 다른 형식 값은 CSV에 유지됩니다. Status=OK는 모든 형식의 모든 표본에서 수렴과 기준 유효성이 확인됐다는 뜻이며 정확도 목표 달성을 뜻하지 않습니다.

기존 결과도 재실험 없이 다음처럼 다시 표시할 수 있습니다.

```powershell
.\work\pagerank-venv\Scripts\python.exe .\outputs\show_results.py "outputs\results\실행폴더이름"
```

종료 norm/tolerance → 반복 횟수 → 총 계산시간 → 기준 벡터 오차 → 순위 안정성 순서로 분석합니다.

같은 tolerance 비교는 norm 정의가 반복 수와 시간에 미치는 영향을 보여줍니다. 같은 tolerance가 같은 정확도를 의미하지는 않습니다. 일반적으로 동일한 Δ에 대해 L∞ ≤ L2 ≤ L1입니다.

비슷한 정확도 비교는 같은 그래프 seed와 저장 형식 안에서 수행합니다. 예를 들어 기준 L1 오차 ≤ 1e-8, Top-k ≥ 0.9 같은 목표를 먼저 정하고, accuracy_valid=True 및 convergence_reached=True인 행만 대상으로 norm별 목표를 달성하는 가장 빠른 tolerance를 비교합니다. tolerance 목록에 목표를 만족하는 행이 없으면 더 엄격한 값을 추가해야 합니다. 서로 다른 그래프의 오차 중앙값이 비슷하다는 이유만으로 동일한 정확도라고 단정하지 않습니다. 요약 Winner는 형식 간 시간 비교이며 정확도 보정된 norm 순위는 아닙니다.

전체 계산시간에는 행렬 생성시간을 합산하지 않습니다. 생성 비용과 저장 메모리는 별도 표로 보고합니다. 작은 그래프의 마이크로초 측정은 호출 오버헤드 영향을 크게 받으므로 본 결론은 충분한 규모에서 반복 측정해 도출합니다.

## 파일 구성과 검증

pagerank_benchmark.py는 그래프 생성·형식 변환·Numba 커널·측정 도구, pagerank_study.py는 실험 설정·기준 계산·정확도·출력 담당입니다. 공유할 때 두 Python 파일, run_benchmark.ps1, requirements.txt, README.md를 함께 전달합니다.

```powershell
.\work\pagerank-venv\Scripts\python.exe -m unittest discover -s outputs -p "test_pagerank.py" -v
```

검증은 norm 정의, dangling을 포함한 세 정점 그래프의 선형방정식 해와 세 구현의 일치, Fixed 반복 수, 기준 계산 실패 처리, 순위/동점 처리를 확인합니다.

