# PageRank Graph-RAG 공개 벤치마크

## 한국어 · Ko-StrategyQA

한국어로 번역된 StrategyQA 검색 벤치마크다. [배포 저장소](https://huggingface.co/datasets/taeminlee/Ko-StrategyQA) 리비전 `7cececf`의 파일을 사용했다. [한국어 검색 평가에 사용한 논문](https://aclanthology.org/2024.emnlp-industry.61/)

- `ko_strategyqa/corpus.jsonl` · 검색 문단 9,251개. 제목과 ID는 영어 원문 기준이며 본문은 한국어다.
- `ko_strategyqa/queries.jsonl` · 전체 질문 2,833개.
- `ko_strategyqa/qrels/dev.tsv` · 검증 질문 592개의 근거 문단 연결 1,145개. 모든 질문·문단 ID의 참조를 확인했다.
- `ko_strategyqa/qrels/train.tsv` · 학습 구간의 연결 4,377개. 이 중 두 행의 질문 ID `43198079fc7c683780fb_1`은 질문 파일에 없다. 원본 행은 보존했다.

이 배포본은 문단 검색 평가에 쓰인다. 원문 하이퍼링크와 생성 답변 채점용 정답 필드는 제공하지 않는다. 근거 표시인 qrels는 검색 평가에 사용한다.

## 영어 · HotpotQA Distractor 검증 세트

[HotpotQA 원 논문](https://aclanthology.org/D18-1259/)과 [공식 Hugging Face 배포본](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/refs%2Fconvert%2Fparquet/distractor/validation)의 검증 세트다. CC BY-SA 4.0으로 배포된다.

- `hotpotqa/validation.parquet` · 배포본. 질문 7,405개 중 bridge 5,918개, comparison 1,487개.
- `hotpotqa/validation.jsonl` · 같은 행을 JSON Lines로 변환한 파일. 질문, 정답, 후보 문맥, 근거 문장 위치를 보존했다.

질문 `5ae61bfd5542992663a4f261`의 근거 문장 번호 902는 배포본의 해당 문맥 범위를 벗어난다. 문서 제목은 후보에 있으며, 원본 번호는 보존했다.

이 검증 세트는 질문별 후보 문맥을 포함한다. 논문의 FullWiki 검색 설정이나 원본 하이퍼링크 그래프를 쓰려면 별도로 [링크가 보존된 위키백과 코퍼스](https://hotpotqa.github.io/wiki-readme.html)를 사용해야 한다. 이 폴더에는 해당 코퍼스가 포함되어 있지 않다.
