"""Run a paired vector/PPR evaluation using a caller-supplied backend."""
import argparse
import csv
import copy
import hashlib
import importlib
import json
import math
import platform
import re
import sys
import time
import uuid
from pathlib import Path

from .evaluate import recall_at_k, summarize

CITATION = re.compile(r'\[([^\[\]]+)\]')
PROMPT = '제공된 근거만 사용해 질문에 답하고, 근거 문장에 [doc_id]를 표시하세요. 근거가 부족하면 부족하다고 말하세요.'


def valid_id(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip() and not any(c in value for c in '[]\r\n')


def read_jsonl(path):
    def reject_constant(value):
        raise ValueError('non-finite JSON number')
    with open(path, encoding='utf-8') as f:
        return [json.loads(line, parse_constant=reject_constant) for line in f if line.strip()]


def validate_inputs(documents, questions):
    docs = {}
    for doc in documents:
        if not isinstance(doc, dict) or not valid_id(doc.get('doc_id')) or not isinstance(doc.get('text'), str):
            raise ValueError('invalid document')
        if doc['doc_id'] in docs:
            raise ValueError('duplicate document ID')
        docs[doc['doc_id']] = doc
    if not docs or not questions:
        raise ValueError('documents and questions must not be empty')
    seen = set()
    for q in questions:
        if not isinstance(q, dict) or not valid_id(q.get('query_id')) or not isinstance(q.get('question'), str) or not q['question'].strip():
            raise ValueError('invalid question')
        if q['query_id'] in seen:
            raise ValueError('duplicate query ID')
        seen.add(q['query_id'])
        gold = q.get('gold_doc_ids')
        if not isinstance(gold, list) or any(not valid_id(x) or x not in docs for x in gold):
            raise ValueError('invalid or unknown gold document ID')
    return docs


def validate_results(results, docs, limit):
    if not isinstance(results, list) or len(results) > limit:
        raise ValueError('invalid result list or count')
    seen, clean = set(), []
    for item in results:
        if not isinstance(item, dict) or not valid_id(item.get('doc_id')) or item['doc_id'] not in docs:
            raise ValueError('invalid or unknown result ID')
        score = item.get('score')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('invalid result score')
        if item['doc_id'] not in seen:
            seen.add(item['doc_id'])
            clean.append({'doc_id': item['doc_id'], 'score': score})
    return clean


def write_jsonl(file, value):
    file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    file.flush()


def retrieve(backend, question, docs, k, candidate_count, repeat):
    base = dict(query_id=question['query_id'], question=question['question'], repeat_index=repeat, k=k, candidate_count=candidate_count,
                gold_doc_ids=question['gold_doc_ids'], retrieved_doc_ids=[], scores=[], recall_at_k=None,
                query_embedding_ms=None, vector_search_ms=None, ppr_ms=None, retrieval_total_ms=None,
                converged=None, iterations=None, status='error', error=None)
    vector, ppr = dict(base, method='vector'), dict(base, method='ppr')
    start = time.perf_counter()
    try:
        candidates = validate_results(backend.vector_search(question['question'], candidate_count), docs, candidate_count)
        elapsed = (time.perf_counter() - start) * 1000
        vector.update(vector_search_ms=elapsed, retrieval_total_ms=elapsed, status='ok')
        selected = candidates[:k]
        vector.update(retrieved_doc_ids=[x['doc_id'] for x in selected], scores=[x['score'] for x in selected])
        vector['recall_at_k'] = recall_at_k(vector['retrieved_doc_ids'], question['gold_doc_ids'], k)
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        vector.update(vector_search_ms=elapsed, retrieval_total_ms=elapsed, error=type(exc).__name__)
        ppr.update(vector_search_ms=elapsed, error='vector_search_failed')
        return vector, ppr
    ppr['vector_search_ms'] = elapsed
    start = time.perf_counter()
    try:
        result = backend.ppr_search([dict(item) for item in candidates], k)
        if not isinstance(result, dict) or not isinstance(result.get('converged'), bool):
            raise ValueError('invalid PPR convergence')
        iterations = result.get('iterations')
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
            raise ValueError('invalid PPR iteration count')
        selected = validate_results(result.get('results'), docs, k)
        ppr_ms = (time.perf_counter() - start) * 1000
        ppr.update(ppr_ms=ppr_ms, retrieval_total_ms=elapsed+ppr_ms, converged=result['converged'], iterations=iterations,
                   retrieved_doc_ids=[x['doc_id'] for x in selected], scores=[x['score'] for x in selected])
        if result['converged']:
            ppr.update(status='ok', recall_at_k=recall_at_k(ppr['retrieved_doc_ids'], question['gold_doc_ids'], k))
        else:
            ppr.update(status='ppr_not_converged', error='ppr_not_converged')
    except Exception as exc:
        ppr_ms = (time.perf_counter() - start) * 1000
        ppr.update(ppr_ms=ppr_ms, retrieval_total_ms=elapsed+ppr_ms, error=type(exc).__name__)
    return vector, ppr


def answer(backend, question, row, docs, budget):
    result = dict(query_id=row['query_id'], method=row['method'], repeat_index=row['repeat_index'],
                  context=[], prompt=PROMPT, answer=None, citations=[], status='not_generated', error=None, generation_ms=None)
    if row['status'] != 'ok':
        result['status'] = 'retrieval_failed'
        return result
    remaining = budget
    for doc_id in row['retrieved_doc_ids']:
        prefix = len(f'[{doc_id}] ')
        if remaining <= prefix:
            break
        text = docs[doc_id]['text'][:remaining-prefix]
        result['context'].append({'doc_id': doc_id, 'text': text})
        remaining -= prefix + len(text)
    if not callable(getattr(backend, 'generate_answer', None)):
        return result
    start = time.perf_counter()
    try:
        response = backend.generate_answer(question['question'], [dict(x) for x in result['context']], PROMPT)
        if not isinstance(response, dict) or not isinstance(response.get('answer'), str) or not isinstance(response.get('citations'), list):
            raise ValueError('invalid answer response')
        citations = response['citations']
        if any(not valid_id(x) for x in citations):
            raise ValueError('invalid citation ID')
        result.update(answer=response['answer'], citations=citations)
        actual = CITATION.findall(response['answer'])
        allowed = {x['doc_id'] for x in result['context']}
        if not citations or not actual:
            result['status'] = 'missing_citation'
        elif set(citations) != set(actual) or not set(citations) <= allowed:
            result['status'] = 'invalid_citation'
        else:
            result['status'] = 'ok'
    except Exception as exc:
        result.update(status='error', error=type(exc).__name__)
    result['generation_ms'] = (time.perf_counter() - start) * 1000
    return result


def write_cases(path, rows, valid, repeats, demo):
    index = {(r['query_id'], r['method'], r['repeat_index']): r for r in rows}
    groups = {'개선': [], '악화': [], '변화 없음': []}
    for q in valid:
        delta = sum(index[q, 'ppr', i]['recall_at_k'] - index[q, 'vector', i]['recall_at_k'] for i in range(repeats)) / repeats
        group = '개선' if delta > 1e-12 else '악화' if delta < -1e-12 else '변화 없음'
        groups[group].append((q, delta))
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# 사례 분석\n\n' + ('**합성 데모 결과: 실제 검색 평가가 아닙니다.**\n\n' if demo else '') + '반복별 Recall 차이의 평균으로 분류했습니다. 원문과 방향 링크를 대조하기 전에는 원인을 단정할 수 없습니다.\n')
        for name, cases in groups.items():
            f.write(f'\n## {name}\n\n')
            if not cases:
                f.write('해당 사례 없음.\n')
            for q, delta in cases:
                f.write(f'- {q}: {index[q, "vector", 0]["question"]}; 평균 차이 {delta:+.3f}; 정답 {index[q, "vector", 0]["gold_doc_ids"]}\n')
                for i in range(repeats):
                    f.write(f'  - 반복 {i}: vector {index[q, "vector", i]["retrieved_doc_ids"]}, PPR {index[q, "ppr", i]["retrieved_doc_ids"]}\n')


def positive(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('must be an integer')
    if n <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def nonnegative(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('must be an integer')
    if n < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--documents')
    parser.add_argument('--questions')
    parser.add_argument('--backend')
    parser.add_argument('--k', type=positive, default=2)
    parser.add_argument('--candidate-count', type=positive, default=3)
    parser.add_argument('--warmup', type=nonnegative, default=1)
    parser.add_argument('--repeats', type=positive, default=5)
    parser.add_argument('--context-chars', type=positive, default=4000)
    parser.add_argument('--output', default='results')
    args = parser.parse_args(argv)
    if args.candidate_count < args.k:
        parser.error('candidate-count must be >= k')
    if args.demo:
        if args.documents or args.questions or args.backend:
            parser.error('--demo cannot be combined with input or backend options')
        root = Path(__file__).parent / 'fixtures'
        args.documents, args.questions, args.backend = str(root / 'documents.jsonl'), str(root / 'questions.jsonl'), 'integration.demo'
    elif not all((args.documents, args.questions, args.backend)):
        parser.error('provide --documents, --questions and --backend, or use --demo')
    documents, questions = read_jsonl(args.documents), read_jsonl(args.questions)
    docs = validate_inputs(documents, questions)
    backend = importlib.import_module(args.backend).create_backend(copy.deepcopy(documents))
    if not callable(getattr(backend, 'vector_search', None)) or not callable(getattr(backend, 'ppr_search', None)):
        raise ValueError('backend must provide vector_search and ppr_search')
    run_dir = Path(args.output) / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {'python': sys.version, 'platform': platform.platform(), 'prompt': PROMPT,
                           'timing': 'vector_search_ms includes question embedding; retrieval includes result validation and excludes input loading, recall calculation, context and file writes',
                           'demo_is_synthetic': args.demo,
                           'documents_sha256': hashlib.sha256(Path(args.documents).read_bytes()).hexdigest(),
                           'questions_sha256': hashlib.sha256(Path(args.questions).read_bytes()).hexdigest()}
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    warmup_failures = 0
    for _ in range(args.warmup):
        for q in questions:
            warmup_failures += sum(r['status'] != 'ok' for r in retrieve(backend, q, docs, args.k, args.candidate_count, -1))
    config['warmup_failed_attempts'] = warmup_failures
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = []
    with open(run_dir / 'per_query.jsonl', 'x', encoding='utf-8') as raw, open(run_dir / 'answers.jsonl', 'x', encoding='utf-8') as answers:
        for q in questions:
            for i in range(args.repeats):
                pair = retrieve(backend, q, docs, args.k, args.candidate_count, i)
                if i == 0:
                    answer_pair = pair
                for row in pair:
                    rows.append(row)
                    write_jsonl(raw, row)
            for row in answer_pair:
                write_jsonl(answers, answer(backend, q, row, docs, args.context_chars))
    summary, valid = summarize(rows, [q['query_id'] for q in questions], {q['query_id']: q['gold_doc_ids'] for q in questions}, args.repeats)
    with open(run_dir / 'summary.csv', 'x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    write_cases(run_dir / 'cases.md', rows, valid, args.repeats, args.demo)
    if args.demo:
        print('SYNTHETIC DEMO: results are not a real retrieval evaluation.')
    print(run_dir)
    return run_dir


if __name__ == '__main__':
    main()
