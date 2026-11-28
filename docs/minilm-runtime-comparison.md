# MiniLM 검색 구현 비교

[이슈 #10](https://github.com/LhsD235/PageRank_Graph-RAG/issues/10)의 비교 기준은 최종 240문항을 평가한 [PR #9의 통합 백엔드](https://github.com/LhsD235/PageRank_Graph-RAG/blob/07699bf8d1c6f1c445a420d67cd9894512a8db52/study_backend.py)다. 팀 공통 재현 경로로 이 PyTorch 구현과 [동결된 모델 리비전](https://github.com/LhsD235/PageRank_Graph-RAG/blob/07699bf8d1c6f1c445a420d67cd9894512a8db52/study-models.json)을 사용하도록 제안한다. `Hyeonseop`의 ONNX CLI는 인계용 20문항에서 데이터와 채점을 연결한 별도 검증 경로다.

공통 문단 2,973개와 인계용 질문 20개에서 문단·질문 임베딩, 전체 코사인 점수 59,460개, 상위 1·2·5·10개 문단의 순서를 비교했다. 별도 입력 세 개로 254 내용 토큰 이하, 두 창, 세 창의 임베딩도 비교했다. 최종 평가 질문과 정답은 이 비교에 사용하지 않았다.

PyTorch 기준과 원래 ONNX를 비교한 뒤, 동일 리비전의 PyTorch·ONNX와 ONNX 리비전 간 결과도 각각 비교했다. 임베딩 L2 거리 허용치는 `1e-4`, 코사인 점수 절대 차이 허용치는 `1e-5`로 정했다. 순위 일치는 허용 오차 없이 문단 ID와 순서로 판정했다. 두 구현은 실행 방식과 정밀도, 배치 크기, CPU 스레드 수가 다르므로 비교는 이 입력의 수치·순위에 한정한다. 실행시간과 메모리는 측정 범위 밖이다.

## 결과

| 비교 | 문단 임베딩 최대 L2 거리 | 코사인 점수 최대 절대 차이 | 상위 10개 순서 일치 |
| --- | ---: | ---: | ---: |
| 본실험 PyTorch와 인계용 ONNX | 1.03e-6 | 2.76e-7 | 20/20 |
| 같은 리비전의 PyTorch와 ONNX | 1.03e-6 | 2.76e-7 | 20/20 |
| 두 리비전의 ONNX | 0 | 0 | 20/20 |

두 ONNX 리비전의 모델 파일과 토크나이저는 각각 SHA-256이 일치했다. 같은 리비전으로 맞춰도 PyTorch와 ONNX 사이에 같은 수준의 오차가 관측됐다. 이 입력에서 관측된 차이는 ONNX 리비전 변경으로 설명되지 않으며 런타임과 수치 처리 차이에 해당한다. 내용 토큰 8·261·518개 입력의 PyTorch와 ONNX 임베딩 L2 거리는 각각 `7.56e-7`, `2.48e-7`, `4.76e-7`이었다. 패키지 버전, 파일 해시, k별 일치 수는 [측정 JSON](minilm-runtime-comparison.json)에 있다.

## 재현

Python 3.14 환경의 `Hyeonseop` 작업 폴더에서 실행한다. 비교 스크립트는 학습·평가 프로토콜에 쓰인 인코딩 메서드를 호출하고, 그래프 없이 벡터 검색 점수를 계산한다. 최초 실행에 고정된 모델 파일을 내려받는다.

```powershell
python -m pip install -r requirements-retrieval.txt torch==2.15.0 transformers==5.24.0 numpy==2.5.5 scipy==1.18.1
git archive --format=zip --output=minilm-study-source.zip 07699bf8d1c6f1c445a420d67cd9894512a8db52 study_backend.py study_graph_ppr.py study-models.json
Expand-Archive -LiteralPath minilm-study-source.zip -DestinationPath minilm-study-source
python -X utf8 compare_minilm_retrieval.py minilm-study-source data/hotpotqa_study docs/minilm-runtime-comparison.json
```
