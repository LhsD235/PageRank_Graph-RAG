"""Run the real 20-question handoff and audit its raw records."""
import csv
import json
from collections import Counter
from pathlib import Path

from integration.run import main as run


def verify(directory):
    directory = Path(directory)
    root = Path(__file__).resolve().parent
    queries = [json.loads(line) for line in (root / 'data/hotpotqa_study/handoff_queries.jsonl').read_text(encoding='utf-8').splitlines()]
    expected_ids = {q['id'] for q in queries}
    assert len(expected_ids) == 20, 'handoff must contain exactly 20 distinct development questions'
    rows = [json.loads(line) for line in (directory / 'per_query.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 120, 'expected 20 questions x 2 methods x 3 repeats'
    assert {r['query_id'] for r in rows} == expected_ids
    assert Counter((r['query_id'], r['method'], r['repeat_index']) for r in rows) == Counter(
        (qid, method, repeat) for qid in expected_ids for method in ('vector', 'ppr') for repeat in range(3))
    errors = [r for r in rows if r['status'] != 'ok']
    assert not errors, f'real handoff contains {len(errors)} failed attempts'
    for row in rows:
        assert len(row['retrieved_doc_ids']) == 10
        assert len(set(row['retrieved_doc_ids'])) == 10
        assert len(row['seed_doc_ids']) == 5
        assert set(row['metrics_at_k']) == {'1', '2', '5', '10'}
        assert row['query_embedding_ms'] is not None and row['retrieval_total_ms'] > 0
        if row['method'] == 'ppr':
            assert row['converged'] and 0 < row['iterations'] <= 1000
    for qid in expected_ids:
        for method in ('vector', 'ppr'):
            selected = [r for r in rows if r['query_id'] == qid and r['method'] == method]
            assert all(r['retrieved_doc_ids'] == selected[0]['retrieved_doc_ids'] for r in selected)
    warmups = [json.loads(line) for line in (directory / 'warmup.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(warmups) == 10 and all(r['status'] == 'ok' for r in warmups)
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    assert config['backend'] == 'study_backend' and not config['demo_is_synthetic']
    assert config['frozen_snapshot']['backend']['synthetic'] is False
    summary = list(csv.DictReader((directory / 'summary.csv').open(encoding='utf-8', newline='')))
    report = {'passed': True, 'scope': 'development_handoff_only_not_final_240',
              'questions': 20, 'attempts': len(rows), 'warmup_attempts': len(warmups),
              'failures': len(errors), 'repeat_rankings_identical': True,
              'overall_summary': [r for r in summary if r['question_type'] == 'all'],
              'run_directory': str(directory.resolve())}
    (directory / 'handoff_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'overall_summary'}, indent=2))
    return report


if __name__ == '__main__':
    folder = run(['--dataset', str(Path(__file__).resolve().parent / 'data/hotpotqa_study'),
                  '--split', 'handoff', '--backend', 'study_backend', '--retrieval-only'])
    verify(folder)
