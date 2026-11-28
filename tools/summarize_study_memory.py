"""Render the diagnostic JSON as a report without modifying experiment results."""
import argparse
import json
from pathlib import Path
from statistics import median


def render(data):
    reports = data['reports']
    warm = [r for r in reports if r['cache_state'] == 'warm']
    cold = [r for r in reports if r['cache_state'] == 'cold_rebuild']
    assert len(warm) == 6 and len(cold) == 1
    assert data['environment_before']['matches'] and data['environment_after']['matches']
    assert data['original_results_unchanged']
    assert all(r['query_attempts'] == 720 and r['failures'] == 0 and r['frozen_rankings_match'] for r in reports)
    csr = reports[0]['csr']
    assert all(r['csr'] == csr for r in reports)
    mib = lambda value: f'{value / 1048576:.3f}'
    lines = ['# PR #9 메모리 추가 진단 · 2026-11-28', '',
             '이슈 #11의 메모리 보고를 위한 별도 추가 측정이다. 2026-11-23 실행 당시의 메모리를 소급 측정한 값이 아니다. 기존 최종 품질·시간 결과와 동결 명세를 수정하지 않았다.', '',
             '## 환경과 원본 보존', '',
             '- CPU: 12th Gen Intel Core i7-1260P (12 cores / 16 logical CPUs). CPU 추론 스레드 2개.',
             f"- OS: `{data['environment_before']['platform']}`",
             f"- Python: `{data['environment_before']['python'].splitlines()[0]}`",
             f"- 설치 패키지 {data['environment_before']['package_count']}개 목록·버전, Python/OS, 동결 입력·모델/산출물·당시 소스의 SHA-256을 측정 전후 확인: 모두 일치.",
             '- MiniLM revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, en_core_web_sm 3.8.0. 실제 전체 목록은 원시 memory-report.json의 environment_before/frozen에 있다.',
             '- 원래 최종 결과 폴더의 모든 파일과 study-freeze.json 해시가 측정 전후 동일하다.',
             '- 모니터는 ctypes 등 Python 표준 라이브러리만 사용했다. 원래 가상 환경에 패키지를 설치하거나 backend 소스를 수정하지 않았다.', '',
             '## CSR 배열의 정확한 메모리', '',
             '동일 그래프: 문서 2,973개 + 개체 22,613개 = 25,586노드, 방향 간선 77,910개. 아래는 메모리에 올라간 NumPy 배열의 nbytes이며 .npy 파일 헤더나 Python 객체 오버헤드를 포함하지 않는다.', '',
             '| 배열 | 원소 수 | dtype | 바이트 |', '|---|---:|---|---:|']
    for name in ('data', 'indices', 'indptr'):
        row = csr[name]
        lines.append(f"| {name} | {row['size']:,} | {row['dtype']} | {row['nbytes']:,} |")
    lines += [f"| **합계** | | | **{csr['total_bytes']:,}** |", '',
              f"CSR 세 배열 합계는 **{mib(csr['total_bytes'])} MiB**이다. 별도 dangling 배열은 {csr['dangling_bytes']:,}바이트, 문서 벡터 배열은 {csr['document_vectors_bytes']:,}바이트다. 매핑 dict·문자열·모델·라이브러리·임시 버퍼 등은 이 CSR 합계에 포함되지 않는다.", '',
              '## 프로세스 전체 RSS 측정법', '',
              '- Windows GetProcessMemoryInfo의 WorkingSetSize를 현재 RSS 대응값으로, PeakWorkingSetSize를 측정 종료 시점까지의 프로세스 생애 최고 working set으로 기록했다. Private Bytes/commit과 구분한다.',
              '- 단계별로 OS 최고치를 초기화할 수 없으므로, 구축/워밍업/질의의 단계별 최고치는 현재 WorkingSetSize를 목표 10ms 주기로 샘플링한 **관측 최고치**다. 순간 피크를 놓칠 수 있으며 정확한 단계별 OS high-water mark라고 표현하지 않는다.',
              '- 단계 시작·종료 RSS, 누적 OS 최고치, 샘플 수와 최대 관측 샘플 간격도 원시 JSON/JSONL에 기록했다.',
              '- 벡터/PPR은 각각 새 Python 프로세스에서 3회 측정했다. 회차별 실행 순서는 고정 난수 42로 섞고 동시에 실행하지 않았다.',
              '- 프로세스마다 해당 방식으로 개발 5문항 워밍업 후 최종 240문항을 각각 3회(720회) 질의했다. 7개 프로세스의 5,040개 질의 모두 성공하고 원래 최종 순위와 일치했다.',
              '- warm 프로세스는 원래 동결 문서 벡터·개체 캐시를 읽고 그래프를 구성한다. cold_rebuild 1회는 새 복사본에서 문서 벡터·NER 캐시 없이 인덱스를 다시 만들었다. 원래 캐시는 삭제하지 않았다.', '',
              '### 독립 프로세스별 원시 최고치', '',
              '| 캐시 | 방식/회차 | OS 생애 peak RSS (bytes) | 같은 값 (MiB) | 구축 관측 최고 (bytes) | 질의 관측 최고 (bytes) |',
              '|---|---|---:|---:|---:|---:|']
    counts = {}
    for report in reports:
        key = report['cache_state'], report['method']
        index = counts.get(key, 0)
        counts[key] = index + 1
        peak = report['os_lifetime_peak_rss_bytes_at_measurement_end']
        lines.append(f"| {key[0]} | {key[1]}/{index + 1} | {peak:,} | {mib(peak)} | {report['phases']['imports_and_backend_setup']['sampled_peak_rss_bytes']:,} | {report['phases']['queries']['sampled_peak_rss_bytes']:,} |")
    lines += ['', '### Warm 3회 요약 (MiB)', '',
              '| 방식 | OS 생애 최고치 중앙값 [최소–최대] | 구축 관측 최고치 중앙값 | 질의 관측 최고치 중앙값 |',
              '|---|---|---:|---:|']
    for method in ('vector', 'ppr'):
        selected = [r for r in warm if r['method'] == method]
        peaks = [r['os_lifetime_peak_rss_bytes_at_measurement_end'] for r in selected]
        setup = median(r['phases']['imports_and_backend_setup']['sampled_peak_rss_bytes'] for r in selected)
        query = median(r['phases']['queries']['sampled_peak_rss_bytes'] for r in selected)
        lines.append(f'| {method} | {mib(median(peaks))} [{mib(min(peaks))}–{mib(max(peaks))}] | {mib(setup)} | {mib(query)} |')
    gap = max(p['largest_observed_sample_gap_s'] for r in reports for p in r['phases'].values())
    lines += ['', f'전체 단계의 최대 실제 샘플 간격은 {gap * 1000:.2f}ms였다. 따라서 단계별 관측 최고치는 하한에 가까운 관측값으로 해석해야 한다.', '',
              '## 해석과 한계', '',
              '- **CSR 약 0.99MiB와 수백 MiB인 전체 프로세스 RSS는 서로 다른 지표다.** 배열 크기만으로 전체 메모리 부담을 설명하지 않는다.',
              '- 원래 통합 backend는 vector 방식도 그래프를 준비해 보유한다. 위 비교는 그 실제 실행 구조를 유지했으며, 그래프가 없는 순수 벡터 backend와 비교한 ablation이 아니다.',
              '- 따라서 두 RSS 값을 단순 차감해 순수 PPR 추가 메모리라고 주장하지 않는다. 모델·할당기 재사용·공유 페이지·계측기·원본 순위 대조 자료·샘플 저장 비용도 들어 있다.',
              '- cold 값은 한 번의 전체 재구축 진단이며 warm 3회와 같은 반복 통계로 해석하지 않는다. 구축에는 라이브러리 import·모델 로드도 포함된다.',
              '- 단계별 관측치는 Python GIL/스케줄러 때문에 순간 피크를 놓칠 수 있다. 전체 OS 최고치는 단계별 최고치를 더한 값이 아니며 질의 단계에서 초기화한 값도 아니다.',
              '- 이번 추가 측정의 시간은 기존 최종 검색 시간표를 대체하지 않는다. 원래 품질 결과는 재산출·수정하지 않았고 순위 일치만 검증했다.', '',
              '## 재현과 원시 기록', '',
              '동결 환경의 Python과 원래 자료 경로를 사용한다. output은 존재하지 않는 새 폴더여야 한다. 환경 불일치 시 실행 전에 중단하고 environment-mismatch.json을 남긴다.', '',
              '```powershell',
              '& <동결환경-Python.exe> -B tools/measure_study_memory.py --root <PR9-원본폴더> --output <새-측정폴더> --include-cold',
              '& <동결환경-Python.exe> -B tools/summarize_study_memory.py <새-측정폴더>/memory-report.json <보고서.md>',
              '```', '',
              '원시 묶음에는 memory-report.json, 각 프로세스 요약 JSON·RSS 시계열·질의별 RSS·로그와 당시 study-freeze.json, 계측 소스/테스트 및 SHA256SUMS.txt가 들어 있다. [메모리 진단 자료](https://github.com/LhsD235/PageRank_Graph-RAG/releases/tag/pr9-memory-diagnostics-20261128)에서 내려받을 수 있다. 원래 PR9 자료는 [자료 공유 릴리스](https://github.com/LhsD235/PageRank_Graph-RAG/releases/tag/pr9-final-240-artifacts-20261123)를 참조한다.', '',
              '측정 정의: [Microsoft PROCESS_MEMORY_COUNTERS](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters), [NumPy ndarray.nbytes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.nbytes.html).']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text(encoding='utf-8'))), encoding='utf-8')
