# 3주차 주간 보고서 | PageRank 기본 구현

## 이번주 진행내역

self-loop를 제외한 동일 그래프에서 Dense·CSR·CSC PageRank를 구현하고, 고정·수렴 반복과 L1·L2·L∞ 기준, 엄격한 기준 벡터 비교를 구성했다. 상세·요약 CSV에 실행 시간·반복 횟수·행렬 메모리·생성 시간·기준 오차·Top-k·Spearman을 기록했다. norm 정의·간선 수와 self-loop 제외·직접해 일치·기준 계산 실패·순위 지표를 검증하는 단위 테스트 6개를 통과했으며, 규모·밀도·Norm·Crossover 실험을 완료했다.

## 구현과 검증

```mermaid
flowchart LR
A["방향 그래프 생성"] --> B["간선별 전이확률 계산"]
B --> C["Dense·CSR·CSC 저장"]
C --> D["PageRank 점수 갱신"]
D --> E["댕글링 노드 보정·수렴 판정"]
E -->|반복| D
E --> F["계산 결과 일치 확인·CSV 저장"]
```

동일한 그래프를 세 저장 형식으로 계산하고 수렴 여부와 결과 일치를 확인해 CSV에 저장했다.

### 그래프 구성과 저장 형식

`make_normalized_coo`는 self-loop를 뺀 `n(n-1)`개 후보에서 간선을 중복 없이 뽑고, 실제 간선 수를 `round(n(n-1)×density)`로 정한다. seed는 기본 seed·정점 수·밀도·표본 번호로 정해 실험 순서가 바뀌어도 같은 조건에서 같은 그래프를 재현한다. 공통 COO 입력은 성능 측정에서 제외한다.

```python
possible_edges = vertices * (vertices - 1)
edge_count = int(round(possible_edges * density))
flat = rng.choice(possible_edges, size=edge_count, replace=False)
rows64 = flat // (vertices - 1)
columns64 = flat % (vertices - 1)
columns64 += columns64 >= rows64  # diagonal 건너뛰기
```

`rows`는 출발 정점, `columns`는 도착 정점이다. 출발 차수 `dᵤ`로 각 간선 가중치를 정한다.

$$
w_{u\to v}=\frac{1}{d_u}\qquad(d_u>0)
$$

각 정점에서 나가는 간선 가중치의 합은 1이다. `out_degree == 0.0`인 정점은 dangling node로 별도 처리한다. 기존 주차에서는 열을 출발 정점, 행을 도착 정점으로 정의했지만, 현재 희소행렬 W는 반대로 저장하므로 기존 전이행렬은 Wᵀ다. Dense는 Wᵀ를 저장하고 CSR·CSC는 W를 저장해 순회 방향으로 같은 Wᵀp를 계산한다. self-loop 제외에 따른 밀도 정의 `m/[n(n-1)]`는 2주차와 같다.

$$
d=\frac{m}{n(n-1)}
$$

세 저장 형식은 같은 COO 그래프와 전이확률을 사용하므로 계산 차이는 저장 구조와 접근 순서에서 생긴다.

```python
def make_dense():
    matrix = np.zeros((vertices, vertices), dtype=np.float64)
    matrix[columns, rows] = weights
    return matrix

def make_csr():
    matrix = sparse.coo_matrix(
        (weights, (rows, columns)), shape=(vertices, vertices)
    ).tocsr()
    matrix.sort_indices()
    return matrix

def make_csc():
    matrix = sparse.coo_matrix(
        (weights, (rows, columns)), shape=(vertices, vertices)
    ).tocsc()
    matrix.sort_indices()
    return matrix
```

### PageRank 갱신과 형식별 커널

초기 점수는 정점마다 `1/n`, 기본 감쇠계수는 `α=0.85`다. 다음 점수에는 링크를 통한 기여, 무작위 이동, dangling 점수의 균등 재분배를 더한다. Google 행렬 전체를 만들지 않고 링크 가중치와 점수 벡터로 계산한다.

$$
p_v^{(k+1)}=\alpha\sum_{u:d_u>0}W_{uv}p_u^{(k)}+\frac{1-\alpha}{n}+\frac{\alpha}{n}\sum_{u:d_u=0}p_u^{(k)}
$$

댕글링 노드 점수 합을 모든 정점에 나눠 공통 항 `base`에 더한다.

```python
dangling_mass = 0.0
for u in range(n):
    if dangling[u]:
        dangling_mass += rank[u]

base = (1.0 - damping) / n + damping * dangling_mass / n
```

현재 점수 `rank`와 다음 점수 `next_rank`를 분리해 한 반복 안에 갱신 전후 값이 섞이지 않게 한다.

**Dense**는 도착 정점별로 모든 출발 정점을 순회해 반복당 `O(n²)`로 계산한다.

```python
for v in range(n):
    incoming = 0.0
    for u in range(n):
        incoming += transition_transpose[v, u] * rank[u]
    next_rank[v] = base + damping * incoming
```

**CSR(push)**은 출발 정점 행을 따라 실제 간선으로 점수를 보내며, 반복당 `O(n+m)`이다.

```python
next_rank.fill(base)
for u in range(n):
    scaled_rank = damping * rank[u]
    for p in range(indptr[u], indptr[u + 1]):
        next_rank[indices[p]] += scaled_rank * weights[p]
```

**CSC(pull)**은 도착 정점 열에서 들어오는 점수를 모으며, 반복당 `O(n+m)`이다.

```python
for v in range(n):
    incoming = 0.0
    for p in range(indptr[v], indptr[v + 1]):
        incoming += rank[indices[p]] * weights[p]
    next_rank[v] = base + damping * incoming
```

세 방식은 같은 시작값·감쇠계수·dangling 처리를 쓴다. 합산 순서가 달라 작은 부동소수점 차이는 생길 수 있다.

### 종료 기준과 오차 해석

`fixed`는 20회 반복하고 수렴 검사를 생략한다. `converged`는 L1·tolerance `10⁻¹⁰`을 기본으로 하며, 심화 실험에서 같은 그래프에 L1·L2·L∞와 여러 tolerance를 적용한다. 수렴 판정의 최대 반복은 1,000회다.

```python
@njit(cache=True)
def residual_norm(next_rank, rank, norm_code):
    error = 0.0
    for v in range(rank.size):
        delta = abs(next_rank[v] - rank[v])
        if norm_code == 1:
            error += delta
        elif norm_code == 2:
            error += delta * delta
        else:
            error = max(error, delta)
    return np.sqrt(error) if norm_code == 2 else error
```

잔차는 연속 반복 벡터의 차이다. `residual < tolerance`이면 `convergence_reached=True`, 최대 반복에 이르면 `False`로 기록한다.

```python
error = residual_norm(next_rank, rank, norm_code)
rank, next_rank = next_rank, rank

if stop_on_convergence and error < tolerance:
    return rank, iteration, error, True
```

`final_residual`은 마지막 두 반복의 차이, `format_max_error`는 같은 case의 Dense와 성분별 차이, `reference_error_l1/l2/linf`는 기준 벡터와의 오차다. 서로 다른 값을 측정한다.

잔차와 실제 해 π의 차이는 같지 않다. 1주차의 수축 부등식에 따라 다음 관계가 성립한다.

$$
\left\|p^{(k+1)}-\pi\right\|_1\le\frac{\alpha}{1-\alpha}r_k
$$

α=0.85일 때 계수는 약 5.67이다. tolerance `10⁻¹⁰`은 연속 반복 간 차이 기준이며, 실제 해와의 L1 오차 상한은 약 5.67×10⁻¹⁰이다.

## 실험 설계

### 기존 CSV의 한계와 최종 실험 기준

이전 CSV는 정점 500·1,000·2,000개, 밀도 0.1%·1%·10%·50%, 조건당 그래프 3개로 구성됐다. 상세 결과 216행과 조건·모드별 요약 24행이 있다.

| 확인 항목 | 저장된 결과 |
| --- | --- |
| 수렴 모드의 수렴 성공 | 108행 모두 True |
| 수렴까지 반복 횟수 | 6~95회 |
| 수렴 모드의 최대 final_residual | 약 9.94×10⁻¹¹ |
| 전체 모드의 최대 format_max_error | 약 1.08×10⁻¹⁷ |
| 전체 모드에서 점수 합과 1의 최대 차이 | 약 4.88×10⁻¹⁵ |

이전 CSV에서 세 형식 간 점수 차이와 점수 합 오차는 부동소수점 오차 범위였고, 당시 모든 수렴 결과가 잔차 기준을 만족했다. 현재 코드는 dangling node가 있는 3정점 그래프의 직접 계산 결과와 세 구현을 비교하는 단위 테스트로 검증을 보강했다. 이전 CSV는 과거 구현의 정확성 확인용이며, 최종 성능은 새 그래프 정의로 다시 실행한 CSV를 기준으로 분석한다.

### 측정 조건과 실험 프리셋

Numba 단일 스레드로 계산하고 컴파일·워밍업은 시간 측정에서 제외한다. 형식별 실행 순서를 무작위화해 반복 측정하고 중앙값과 IQR을 사용한다. 행렬 생성 시간과 배열 메모리는 반복 계산 시간과 분리해 기록한다.

| 실험 | 고정 조건 | 변경 조건 | 실행 명령 |
| --- | --- | --- | --- |
| 규모 | 밀도 1%, L1 | N=500·1,000·2,000·4,000·8,000 | `run_study_plan.ps1 -Study Scale` |
| 밀도 | N=2,000, L1 | 0.1·1·5·10·20·40·60·80% | `run_study_plan.ps1 -Study Density` |
| norm | N=2,000 | 밀도 0.1·10·60%, L1·L2·L∞ | `run_study_plan.ps1 -Study Norm` |
| 전환 구간 | N=2,000, L1 | 40·45·50·55·60·65·70·75·80% | `run_study_plan.ps1 -Study Crossover` |

기본 설정은 `Repeats=3`, `GraphSamples=3`, `BuildRepeats=3`이다. 기준 벡터 계산과 정확도·순위 검증 시간도 벤치마크 타이머에서 제외한다.

### 기준 벡터와 순위 지표

기준 벡터는 SciPy sparse matrix-vector 곱, L1 tolerance `10⁻¹⁴`, 최대 10,000회로 별도 계산한다. 기준 계산이 수렴하지 않으면 정확도와 순위 지표를 무효 처리한다. `Top-k overlap`은 상위 k개 정점 집합의 일치율이고, Spearman은 전체 순위의 상관관계다. 동점이면 정점 ID가 작은 순으로 정렬한다. 같은 tolerance를 적용한 비교와 유사한 기준 오차를 맞춘 비교는 구분한다.

### 실험 환경

| 항목 | 조건 |
| --- | --- |
| CPU | Intel Core i7-1360P, 12코어 16스레드(P-core 4개 + E-core 8개) |
| RAM | 16 GB LPDDR5, 6000 MT/s |
| 실행 환경 | Windows PowerShell, 단일 스레드 Numba |
| 공통 설정 | damping=0.85, float64, Fixed=20회 |
| 본 실험 수렴 기준 | L1, tolerance=1e-10, 최대 1,000회 |
| 측정 반복 | Repeats=3, GraphSamples=3, BuildRepeats=3 |
| 시간에서 제외 | Numba 컴파일·기준 벡터 계산·정확도 및 순위 검증 |
| 요약 통계 | 그래프 표본별 중앙값과 IQR |

> `Tie`는 값이 완전히 같다는 뜻이 아니라, 최솟값과의 차이가 코드의 동률 기준 안에 있다는 뜻이다.

## 결과와 분석

### 규모 실험: 밀도 1% 고정

| N | Dense ms/iter | CSR ms/iter | CSC ms/iter | Dense MiB | CSR/CSC MiB | 승자 |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.1049 | 0.0029 | 0.0029 | 1.91 | 0.030 | CSR/CSC 동률 |
| 1,000 | 0.4686 | 0.0110 | 0.0108 | 7.63 | 0.118 | CSR/CSC 동률 |
| 2,000 | 2.3349 | 0.0496 | 0.0493 | 30.52 | 0.465 | CSR/CSC 동률 |
| 4,000 | 10.3787 | 0.1812 | 0.1889 | 122.07 | 1.846 | CSR |
| 8,000 | 40.9492 | 0.7055 | 0.6927 | 488.28 | 7.354 | CSR/CSC 동률 |

N=8,000에서 CSR·CSC는 Dense보다 반복당 약 58~59배 빠르고 행렬 메모리는 약 66배 적었다. 규모가 커질수록 Dense의 `O(n²)`와 희소 방식의 `O(n+m)` 차이가 뚜렷해졌다. 평균 out-degree 증가로 수렴 반복 횟수는 28회에서 10회로 줄었으므로 전체 수렴 시간은 `ms/iter`와 함께 해석한다.

!규모 실험 터미널 결과

규모 실험 터미널 결과

scale_summary.csv

### 밀도 실험: N=2,000 고정

| 밀도 | Dense ms/iter | CSR ms/iter | CSC ms/iter | Dense MiB | CSR/CSC MiB | 승자 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1% | 2.6620 | 0.0076 | 0.0080 | 30.52 | 0.05 | CSR/CSC 동률 |
| 1% | 2.6890 | 0.0509 | 0.0510 | 30.52 | 0.47 | CSR/CSC 동률 |
| 5% | 2.5358 | 0.2029 | 0.2023 | 30.52 | 2.30 | CSR/CSC 동률 |
| 10% | 2.5182 | 0.3900 | 0.4096 | 30.52 | 4.58 | CSR |
| 20% | 2.6202 | 0.7981 | 0.7979 | 30.52 | 9.16 | CSR/CSC 동률 |
| 40% | 2.5033 | 1.7325 | 1.6969 | 30.52 | 18.31 | CSR/CSC 동률 |
| 60% | 2.3966 | 2.6439 | 2.6146 | 30.52 | 27.46 | Dense |
| 80% | 2.5329 | 3.8975 | 3.7540 | 30.52 | 36.61 | Dense |

Dense의 반복 시간과 메모리는 밀도에 거의 영향을 받지 않고, CSR·CSC의 시간과 메모리는 0이 아닌 원소 수에 거의 비례해 증가했다. 넓은 탐색에서 계산시간 전환은 40~60%, 메모리 전환은 60~80% 사이였다. 생성 시간은 5%에서 CSR이 더 짧았고 10%부터 Dense가 더 짧아 세 전환점이 서로 다름을 보였다.

!밀도 실험 터미널 결과

밀도 실험 터미널 결과

density_summary.csv

### Norm 실험: L1·L2·L∞

| 밀도 | tolerance | L1: CSR 반복/Ref L1 | L2: CSR 반복/Ref L1 | L∞: CSR 반복/Ref L1 |
| --- | --- | --- | --- | --- |
| 0.1% | 1e-4 | 17 / 5.42e-5 | 11 / 1.28e-3 | 8 / 5.21e-3 |
| 0.1% | 1e-10 | 44 / 4.39e-11 | 38 / 9.80e-10 | 36 / 2.62e-9 |
| 10% | 1e-4 | 4 / 4.78e-7 | 2 / 1.49e-4 | 2 / 1.49e-4 |
| 10% | 1e-10 | 8 / 5.07e-12 | 7 / 8.86e-11 | 6 / 1.54e-9 |
| 60% | 1e-4 | 3 / 4.45e-8 | 2 / 2.89e-6 | 1 / 1.89e-4 |
| 60% | 1e-10 | 6 / 1.67e-13 | 5 / 1.08e-11 | 5 / 1.08e-11 |

같은 tolerance에서는 대체로 L∞가 가장 적은 반복, L1이 가장 많은 반복으로 끝났다. 밀도 0.1%, tolerance 1e-4에서 기준 L1 오차는 L1 종료 5.42e-5, L∞ 종료 5.21e-3였다. 따라서 같은 tolerance에서의 속도와 비슷한 최종 정확도에서의 효율은 나눠 봐야 한다. 모든 조건에서 Top-10 일치율은 100%였지만, 이는 이번 그래프의 상위 10개 순위가 안정적이라는 뜻이며 점수 벡터가 같다는 뜻은 아니다.

!Norm 실험 결과: 밀도 0.1%와 10%

Norm 실험 결과: 밀도 0.1%와 10%

!Norm 실험 결과: 밀도 60%

Norm 실험 결과: 밀도 60%

norm_summary.csv

### Crossover 세밀 실험

| 밀도 | Dense ms/iter | CSR ms/iter | CSC ms/iter | 수렴시간 승자 |
| --- | --- | --- | --- | --- |
| 40% | 2.4854 | 1.8570 | 1.7091 | CSR/CSC 동률 |
| 45% | 2.7513 | 2.1893 | 2.1454 | CSR/CSC 동률 |
| 50% | 2.3850 | 2.0489 | 2.0260 | CSR/CSC 동률 |
| 55% | 2.4058 | 2.2700 | 2.4252 | CSR/CSC 동률 |
| 60% | 2.5031 | 2.8317 | 2.6215 | Dense/CSR/CSC 동률 |
| 65% | 2.3828 | 2.7242 | 2.6677 | Dense |
| 70% | 2.3351 | 2.9305 | 2.9175 | Dense |
| 75% | 2.3542 | 3.5362 | 3.5542 | Dense |
| 80% | 2.3478 | 3.7687 | 3.4959 | Dense |

반복당 계산시간과 전체 수렴시간의 전환은 55~65%, 약 60% 부근이었다. 측정 흔들림과 동률 기준을 고려해 정확히 60%로 단정하지 않는다. 메모리는 65%에서 Dense 30.52 MiB, CSR·CSC 29.75 MiB였고 70%에서는 각각 30.52 MiB와 32.04 MiB여서 전환 구간은 65~70%다. 현재 float64와 int32 인덱스의 이론값 약 66.7%와도 일치한다.

!Crossover 세밀 실험 터미널 결과

Crossover 세밀 실험 터미널 결과

crossover_summary.csv

## 결론과 해석상 한계

희소 그래프에서는 CSR과 CSC가 Dense보다 계산시간과 행렬 메모리에서 유리했다. 밀도가 높아지면 계산시간은 약 60%, 메모리는 65~70% 사이에서 전환됐으며 CSR과 CSC 중 한 형식의 일관된 우위는 확인되지 않았다. 같은 tolerance에서는 L∞가 빨리 끝나도 기준 벡터 오차가 더 커 norm 간 비교는 tolerance 기준과 정확도 기준을 구분해야 한다.

- 결과는 i7-1360P 노트북, 단일 스레드 Numba, 현재 자료형과 커널 구현에 대한 것이다.
- `GraphSamples=3`, `Repeats=3` 중앙값이므로 작은 차이보다 추세와 IQR을 우선 해석한다.
- 메모리 값은 행렬 내부 배열 크기이며 Python 프로세스 전체 최대 메모리는 아니다.
- 무작위 그래프 결과이므로 실제 웹 그래프처럼 차수 분포가 치우치면 절대시간과 수렴 횟수가 달라질 수 있다.

## 자료

### 핵심 코드 해설

pagerank_key_code.md

### 관련 코드 및 실험 자료

관련 코드 및 실험 자료

- `pagerank_benchmark.py`: 그래프 생성, Dense·CSR·CSC 변환, Numba PageRank 커널과 시간 측정
- `pagerank_study.py`: 실험 조정, 기준 벡터, 정확도·순위 지표와 CSV 출력
- `run_benchmark.ps1`: 세부 실행 옵션 전달
- `run_study_plan.ps1`: 규모·밀도·norm·crossover 실험 프리셋
- `show_results.py`: 기존 norm 결과를 읽기 쉬운 표로 재출력
- `test_pagerank.py`: 수치·그래프·순위 지표 검증
- `README.md`: 실행 방법과 해석상의 주의사항

### 최신 코드 파일
