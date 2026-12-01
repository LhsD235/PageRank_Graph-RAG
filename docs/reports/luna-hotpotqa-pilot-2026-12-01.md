# Luna 답변 생성 파일럿 · HotpotQA 20문항

[시각화](./week-03-rerun-visualization-2026-12-01.html#generation) · [질문별 답변·순위·채점 JSON](./luna-hotpotqa-pilot-2026-12-01.json)

## 결과

| 지표 | 벡터만 | 벡터 + PageRank |
|---|---:|---:|
| 답변 정확 일치 (EM) | 14/20 (70.0%) | 12/20 (60.0%) |
| 답변 토큰 F1 평균 | 76.7% | 70.0% |
| 상위 10개에 정답 근거 두 문단 포함 | 14/20 | 12/20 |
| Luna가 정답 근거 두 문단을 모두 인용 | 12/20 | 10/20 |
| 답변 보류 (`noanswer`) | 3/20 | 3/20 |

두 방식 모두 정답 11문항, 벡터만 정답 3문항, 결합만 정답 1문항, 둘 다 불일치 5문항. 이 표본에선 벡터가 정확 일치 두 문항 앞섰지만, 표본이 작고 질문당 생성이 한 번이라 전체 240문항이나 다른 생성 모델에 일반화할 수 없다. 특히 이 표본 자체는 벡터 쪽에 두 근거가 더 많이 들어 있었고, 전체 240문항의 근거 회수 방향과 반대였다.

| 질문 요지 | 정답 | 벡터만 | 벡터 + PageRank |
|---|---|---|---|
| 19세기 보헤미아에서 유래한 음악 | Polka | Polka | Amsterdam Polka |
| Fort Kongenstein이 있는 마을이 속한 지역 | the Greater Accra Region | noanswer | Greater Accra Region |

EM은 표기 정규화 후 완전 일치를 요구한다. 예를 들어 두 세션의 ‘Boise, Idaho’는 기준 정답 ‘Boise’와 의미상 호환되지만 EM에서는 불일치다. 문단 인용 집계는 공식 문장 단위 supporting-fact 점수나 사실성 검사와 다르다.

## 재현 조건

- [동결 검색 기록](./issue-12-evaluation.md)의 영어 HotpotQA 최종 240문항 중 질문 ID의 SHA-256 순서로 20문항을 선정했다(연결형 16, 비교형 4; 정답 비참조). 첫 반복의 저장된 각 검색 방식 상위 10개 문단을 순서대로 전달했다.
- 질문별로 A/B의 방법 배정을 결정적 해시로 섞었고, 별도의 `gpt-6-luna` 세션 두 개가 각각 한 쪽의 입력만 받았다. 생성 시 정답 파일, 방법 이름 및 반대쪽 검색 결과를 주지 않았다. 문항당 방식별 답변 1회이며, 독립 API 호출이 아니라 여러 문항을 읽고 직접 답하는 대화형 세션이다.
- 공통 프롬프트: Answer the question in English using only the supplied passages in this record. Give the shortest answer span that answers it (yes/no if applicable). If the passages do not support an answer, output noanswer. Cite the 1-based passage positions that directly support the answer; [] if noanswer.
- 생성이 끝난 뒤 질문 ID로 두 답변을 정답과 짝짓고, [HotpotQA 공식 평가 코드](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)의 답변 EM/F1 정규화·채점 규칙을 적용했다. JSON에는 프롬프트와 입력 해시, 질문별 두 답변, 검색 문단 ID, 인용 순위, 정답 및 점수를 남겼다.
- 답변 생성 지연이나 전체 240문항 생성 점수는 측정하지 않았다.
