# 실제 모델 연결과 개발 검증

2026-11-23 실제 개발 20·60문항과 동결 후 최종 240문항 검증을 완료했다.
수치와 원시 기록 위치는 [검증 보고서](validation-2026-11-23.md)를 참고한다.

`study_backend.py`는 파일럿 TF-IDF가 아닌 실제 MiniLM 의미 임베딩과
spaCy 문서–개체 그래프를 연결한 backend다. GitHub에 자동 업로드하지 않는다.

## 새 컴퓨터에서 준비

프로젝트 폴더에서 Python 3.14로 아래 명령을 실행한다. `python`이 다른 환경이면
해당 Python 실행 파일의 전체 경로를 사용한다. 패키지 버전은 검증 후 생성한
`requirements-study-lock.txt`를 사용한다.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-study-lock.txt
& .\.venv\Scripts\python.exe prepare_study_models.py
& .\.venv\Scripts\python.exe -B -m unittest discover -v
& .\.venv\Scripts\python.exe -B verify_study_handoff.py
& .\.venv\Scripts\python.exe -B verify_real_encoder.py
```

`study-models.json`은 모델명·불변 commit과 개체 모델 버전을 기록한다.
최초 준비 때만 commit을 확인하며 기존 파일을 자동 갱신하지 않는다.
실제 검색 실행은 고정된 로컬 모델만 읽고 네트워크를 사용하지 않는다.

## 알고리즘 규칙

- 문서 원본 ID를 보존한다. 통합 입력의 `doc_id`와 데이터의 `id`를 지원하고
  둘 다 있으면 일치 여부를 검사한다. 파일럿 `paragraphs`는 원래 순서대로 줄바꿈으로 합친다.
- 임베딩에는 `text`만 사용한다. 질문과 문서 모두 비중첩 254 내용 토큰 창을 사용한다.
- 각 창에 모델의 특수 토큰을 추가하고, 패딩을 제외한 mean pooling을 적용한다.
  이 pooling에는 모델 카드 예제와 같이 특수 토큰이 포함된다.
- 창 벡터는 특수·패딩을 제외한 내용 토큰 수로 가중 평균한 뒤 최종 L2 정규화한다.
  내용 토큰이 없는 입력은 조용히 건너뛰지 않고 거부한다.
- CPU, torch 스레드 2개. 코사인 점수의 음수도 벡터 검색 순위에는 보존한다.
- PPR에는 통합 실행기가 선정한 상위 5개 문서의 균등 확률만 전달한다.
- 그래프는 실제 en_core_web_sm 개체, NFKC·casefold·공백 정규화 완전 일치,
  문서↔개체 양방향 CSR이다. dangling 확률은 전체 노드에 균등 분배한다.
- query 캐시는 없다. 두 방식은 각각 질문 임베딩부터 실행한다.
  문서 벡터와 문서 개체만 SHA-256으로 검증한 캐시를 재사용한다.
- 그래프는 모든 문서에서 만든다. 최종 문서 집합에 시드 밖 문서도 포함될 수 있다.
  정렬은 점수 내림차순·문서 ID 오름차순, 상위 10개를 한 번 구해 k별로 평가한다.

## 결과 확인

`verify_study_handoff.py`는 개발 handoff 20개만 실행한다. 질문 ID, 120개 시도,
전 시도 성공, 시드 5개·결과 10개, k=1/2/5/10, 반복별 순위 동일,
질문 임베딩/전체 시간·PPR 수렴 기록, 워밍업 10개 성공을 확인한다.
`results/<실행 폴더>/handoff_verification.json`이 통과 증거다.
실패하면 결과를 삭제하지 않고 원시 기록을 남긴 채 오류로 종료한다.

`per_query.jsonl`, `summary.csv`, `failed_times.jsonl`, `config.json`은 기존
통합 실행기가 생성한다. 전체 성공 질문만 고르는 CSV는 진단용이며 주 결과가 아니다.

전체 개발 60개는 다음 명령으로 별도 검증할 수 있다.

```powershell
& .\.venv\Scripts\python.exe -B -m integration.run --dataset data/hotpotqa_study --split dev --backend study_backend --retrieval-only
```

## 최종 평가와 업로드

개발 검증을 검토하고 모든 소스 수정을 마친 뒤 설정을 동결한다.

```powershell
& .\.venv\Scripts\python.exe -B -m integration.run --dataset data/hotpotqa_study --split final --backend study_backend --retrieval-only --freeze-only study-freeze.json
& .\.venv\Scripts\python.exe -B -m integration.run --dataset data/hotpotqa_study --split final --backend study_backend --retrieval-only --manifest study-freeze.json
```

개발 검증 결과를 최종 240문항 성능으로 표현하지 않는다. 실제 LLM은 필요하지 않다.
`.venv/`, `.study-cache/`, `results/`는 Git에서 제외한다. 코드·테스트·문서·모델 lock·
패키지 lock을 업로드하고 결과를 공유하려면 `results` 안의 필요한 실행 폴더를 별도 첨부한다.
동결 명세는 로컬 모델 경로·환경까지 포함하므로 다른 컴퓨터에서 그대로 쓰는 대신
패키지·모델 lock으로 환경을 만든 뒤 해당 컴퓨터에서 새 명세를 동결한다.
