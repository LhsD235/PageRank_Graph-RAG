# 3주차 PageRank 실험 원본 자료

[이슈 #12](https://github.com/LhsD235/PageRank_Graph-RAG/issues/12#issuecomment-7239359803)에서 요청한 Dense·CSR·CSC 비교 실험의 소스, 실행 설정, 측정 기록이다. `source/`에 원본 코드와 테스트를, `measurements/`에 첨부된 CSV·JSON·실행 기록을 보관했다. 원본 파일의 내용을 보존하고 실행별로 경로를 정리했다. 첨부 파일명과 보관 경로의 대응은 [파일 목록](file-map.tsv)에 있다.

| 3주차 보고서의 표 | 확인한 요약 파일 | 대조 범위 |
| --- | --- | --- |
| 규모 | [요약 CSV](measurements/scale/main_summary.csv) | 고정 반복의 반복당 시간 5개 행 |
| 밀도 | [요약 CSV](measurements/density/main_summary.csv) | 고정 반복의 반복당 시간 8개 행 |
| 성능 전환 구간 | [요약 CSV](measurements/crossover/main_summary.csv) | 고정 반복의 반복당 시간 9개 행 |
| 수렴 기준 | [요약 CSV](measurements/norm/norm_summary.csv) · [별도 실행](measurements/norm-alternate/norm_summary.csv) | CSR 반복 횟수와 기준 L1 오차 6개 행이 두 파일에서 모두 일치 |

각 실험 폴더에 상세 CSV와 `settings.json`이 있다. 수렴 기준 표의 값은 두 실행에서 모두 일치하므로 표에 사용한 실행 하나를 특정할 수 없다. `*-alternate`, `initial-*`, `validation*`과 `earlier-benchmark`에는 첨부에 포함된 다른 실행 기록을 보관했다.

원본 [테스트](source/test_pagerank.py)는 별도 복사본에서 6개 모두 통과했다. 당시 결과 파일에는 Python 3.12.14, NumPy 2.2.6, SciPy 1.15.3, Numba 0.61.2가 기록돼 있다. 테스트 재실행은 현재 가상환경에서 수행했고 성능표는 첨부된 당시 기록과 대조했다.

원본 PowerShell 실행 스크립트는 당시 가상환경의 상대 경로를 사용한다. 현재 환경에서는 필요한 라이브러리를 설치한 뒤 `source/`에서 `python -m unittest -v test_pagerank`로 테스트하거나, `python pagerank_study.py --help`로 직접 실행 옵션을 확인할 수 있다. 재측정 결과는 별도 경로의 `--output-dir`에 저장한다.
