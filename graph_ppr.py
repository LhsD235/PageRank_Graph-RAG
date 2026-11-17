
"""
graph_ppr.py

담당 기능:
1. 문서 간 연결 관계로 그래프 생성
2. Personalized PageRank 계산
3. PPR 점수를 반환하여 검색 결과 재정렬에 활용
"""

import numpy as np
from scipy.sparse import csr_matrix


# ==================================================
# 1. 문서 그래프 생성 함수
# ==================================================

def build_graph(document_index, edges):

    # 문서 ID를 숫자 인덱스로 변환하고
    # 중복된 연결 관계를 제거
    pairs = sorted({
        (
            document_index[edge["source"]],
            document_index[edge["target"]]
        )
        for edge in edges
    })

    # 전체 문서(노드)의 개수
    count = len(document_index)

    # 간선의 출발 노드 목록
    sources = np.array(
        [pair[0] for pair in pairs],
        dtype=int
    )

    # 간선의 도착 노드 목록
    targets = np.array(
        [pair[1] for pair in pairs],
        dtype=int
    )

    # 각 노드에서 나가는 간선의 개수 계산
    degrees = np.bincount(
        sources,
        minlength=count
    )

    # 각 간선의 전이확률 계산
    # 나가는 간선들에 확률을 균등 분배
    incoming = csr_matrix(
        (
            1.0 / degrees[sources],
            (targets, sources)
        ),
        shape=(count, count)
    )

    # 나가는 간선이 없는 노드 확인
    # 이러한 노드를 Dangling Node라고 함
    dangling = degrees == 0

    # 전이확률 행렬과 Dangling Node 정보 반환
    return incoming, dangling


# ==================================================
# 2. Personalized PageRank 계산 함수
# ==================================================

def personalized_pagerank(
    graph,
    scores,
    seed_count,
    damping=0.85,
    tolerance=1e-10
):

    # 그래프 정보 분리
    incoming, dangling = graph
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or incoming.shape != (scores.size, scores.size):
        raise ValueError("scores must match the graph's node count")
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("scores must be finite and nonnegative")
    if isinstance(seed_count, bool) or not isinstance(seed_count, int) or seed_count < 1:
        raise ValueError("seed_count must be a positive integer")
    if not 0 <= damping < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("damping must be in [0, 1) and tolerance must be finite and positive")

    # 기존 검색 점수가 높은 문서들을
    # PPR의 시작점(Seed)으로 선택
    seeds = np.argsort(
        -scores,
        kind="stable"
    )[:seed_count]

    # 개인화 벡터 초기화
    restart = np.zeros_like(scores)

    # 선택된 Seed 문서에 검색 점수 부여
    restart[seeds] = scores[seeds]

    # Seed 점수 합계가 0이면 계산 종료
    if restart.sum() == 0:
        return restart

    # 개인화 벡터 정규화
    # 전체 확률의 합을 1로 만듦
    restart /= restart.sum()

    # 초기 PPR 점수 설정
    rank = restart.copy()

    # Power Iteration 반복 계산
    for _ in range(1000):

        # 그래프를 통한 점수 전파
        # + 개인화 벡터를 통한 순간이동
        # + Dangling Node의 확률 재분배
        next_rank = (
            damping * (incoming @ rank)
            + (
                1 - damping
                + damping * rank[dangling].sum()
            ) * restart
        )

        # 이전 점수와 새로운 점수의 차이 계산
        difference = np.abs(
            next_rank - rank
        ).sum()

        # 점수 차이가 충분히 작으면 수렴 완료
        if difference < tolerance:
            return next_rank

        # 다음 반복을 위해 점수 업데이트
        rank = next_rank

    # 최대 반복 횟수 안에 수렴하지 못한 경우
    raise RuntimeError(
        "Personalized PageRank did not converge"
    )
