"""Run a paired vector/PPR evaluation using a caller-supplied backend."""
import argparse
import csv
import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import random
import sys
import time
import uuid
from pathlib import Path

from .evaluate import KS, recall_at_k, summarize, summarize_common_success, summarize_queries
from evaluate_hotpot_retrieval import score_ranking, read_by_id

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
        if item['doc_id'] in seen:
            raise ValueError('duplicate result document ID')
        seen.add(item['doc_id'])
        clean.append({'doc_id': item['doc_id'], 'score': score})
    return clean


def write_jsonl(file, value):
    file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    file.flush()


def retrieve_method(backend, question, docs, method, k, candidate_count, repeat, seed_count=5, ks=KS):
    """One independent end-to-end attempt. No results/embeddings shared across methods."""
    row = dict(query_id=question['query_id'], question=question['question'],
               question_type=question.get('type', 'unknown'), method=method, repeat_index=repeat,
               k=k, candidate_count=candidate_count, gold_doc_ids=question['gold_doc_ids'],
               retrieved_doc_ids=[], scores=[], seed_doc_ids=[], seed_recall=0., recall_at_k=0.,
               query_embedding_ms=None, vector_search_ms=None, seed_selection_ms=None,
               ppr_ms=None, document_sort_ms=None, retrieval_total_ms=None, failed_elapsed_ms=None,
               converged=None, iterations=None, status='error', error=None)
    start = time.perf_counter()
    stage, stage_start = 'vector_search_ms', start
    try:
        if callable(getattr(backend, 'embed_query', None)) and callable(getattr(backend, 'vector_search_embedding', None)):
            stage = 'query_embedding_ms'
            embedding = backend.embed_query(question['question'])
            row[stage] = (time.perf_counter() - stage_start) * 1000
            stage, stage_start = 'vector_search_ms', time.perf_counter()
            raw = backend.vector_search_embedding(embedding, candidate_count)
        else:
            # Compatibility: embedding is included in this combined phase.
            raw = backend.vector_search(question['question'], candidate_count)
        candidates = validate_results(raw, docs, candidate_count)
        candidates.sort(key=lambda x: (-x['score'], x['doc_id']))
        row[stage] = (time.perf_counter() - stage_start) * 1000
        row['seed_doc_ids'] = [x['doc_id'] for x in candidates[:seed_count]]
        selected = candidates
        if method == 'ppr':
            stage, stage_start = 'seed_selection_ms', time.perf_counter()
            seeds = candidates[:seed_count]
            if not seeds:
                raise ValueError('no seed documents')
            row['seed_doc_ids'] = [x['doc_id'] for x in seeds]
            # The study uses a uniform distribution on the top five documents.
            seeds = [dict(doc_id=x['doc_id'], score=1 / len(seeds)) for x in seeds]
            row[stage] = (time.perf_counter() - stage_start) * 1000
            stage, stage_start = 'ppr_ms', time.perf_counter()
            result = backend.ppr_search(seeds, k)
            if not isinstance(result, dict) or not isinstance(result.get('converged'), bool):
                raise ValueError('invalid PPR convergence')
            iterations = result.get('iterations')
            if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
                raise ValueError('invalid PPR iteration count')
            selected = validate_results(result.get('results'), docs, k)
            row.update(converged=result['converged'], iterations=iterations)
            row[stage] = (time.perf_counter() - stage_start) * 1000
        stage, stage_start = 'document_sort_ms', time.perf_counter()
        selected = sorted(selected, key=lambda x: (-x['score'], x['doc_id']))[:k]
        row.update(retrieved_doc_ids=[x['doc_id'] for x in selected], scores=[x['score'] for x in selected])
        row[stage] = (time.perf_counter() - stage_start) * 1000
        row['status'] = 'ppr_not_converged' if row['converged'] is False else 'ok'
        if row['status'] != 'ok':
            row['error'] = row['status']
    except Exception as exc:
        row[stage] = (time.perf_counter() - stage_start) * 1000
        row['error'] = type(exc).__name__
    row['retrieval_total_ms'] = (time.perf_counter() - start) * 1000
    if row['status'] != 'ok':
        row['failed_elapsed_ms'] = row['retrieval_total_ms']
    # Scoring and serialization are deliberately outside the retrieval timer.
    ids = row['retrieved_doc_ids'] if row['status'] == 'ok' else []
    gold = question['gold_doc_ids']
    row['metrics_at_k'] = {str(cutoff): score_ranking(ids, gold, cutoff) if gold else
                           dict(recall=0., precision=0., all_evidence_rate=0.) for cutoff in ks}
    row['recall_at_k'] = recall_at_k(ids, gold, k) if gold else 0.
    if row['status'] == 'ok' and gold:
        row['seed_recall'] = len(set(row['seed_doc_ids']) & set(gold)) / len(set(gold))
    return row


def retrieve(backend, question, docs, k, candidate_count, repeat, order=('vector', 'ppr'), seed_count=5, ks=KS):
    return tuple(retrieve_method(backend, question, docs, method, k, candidate_count, repeat, seed_count, ks)
                 | {'order_index': position} for position, method in enumerate(order))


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
        f.write('# 공통 성공 질문 사례 분석 (진단 전용)\n\n' + ('**합성 데모 결과: 실제 검색 평가가 아닙니다.**\n\n' if demo else '') + '모든 반복에서 두 방식이 성공한 질문만 포함합니다. 최종 품질표는 실패·누락을 포함한 summary.csv입니다. 반복별 최대 k의 Recall 차이 평균으로 분류했습니다. 원문과 방향 링크를 대조하기 전에는 원인을 단정할 수 없습니다.\n')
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


def load_study(dataset, split):
    documents = [dict(row, doc_id=row['id']) for row in read_by_id(dataset / 'documents.jsonl').values()]
    queries = read_by_id(dataset / f'{split}_queries.jsonl')
    gold = read_by_id(dataset / f'{split}_gold.jsonl')
    if queries.keys() != gold.keys():
        raise ValueError('question and gold IDs differ')
    questions = []
    for qid, query in queries.items():
        evidence = gold[qid].get('evidence')
        if not evidence:
            raise ValueError('empty gold evidence: ' + qid)
        questions.append(dict(query, query_id=qid, gold_doc_ids=list(dict.fromkeys(x['document_id'] for x in evidence))))
    validate_inputs(documents, questions)
    return documents, questions


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_snapshot(args, module, backend):
    """Capture actual local sources, data, distributions and backend-owned artifacts."""
    root = Path(__file__).resolve().parents[1]
    sources = []
    for directory, names, files in os.walk(root):
        names[:] = sorted(name for name in names if name not in
                          ('.venv', '__pycache__', '.git', 'results', '.study-cache'))
        sources.extend(Path(directory) / name for name in files if name.endswith('.py'))
    paths = {str(p.relative_to(root)): sha256(p) for p in sorted(sources)}
    files = [args.documents, args.questions, args.warmup_questions]
    if args.dataset:
        files += [str(Path(args.dataset) / name) for name in
                  ('documents.jsonl', 'dev_queries.jsonl', 'dev_gold.jsonl', 'final_queries.jsonl', 'final_gold.jsonl', 'audit.json')]
    inputs = {str(Path(p).resolve()): sha256(p) for p in files if p}
    metadata = backend.experiment_metadata() if callable(getattr(backend, 'experiment_metadata', None)) else {}
    if not isinstance(metadata, dict):
        raise ValueError('experiment_metadata must return a JSON object')
    for path, expected in metadata.get('artifacts', {}).items():
        if sha256(path) != expected:
            raise ValueError('backend artifact hash mismatch: ' + path)
    snapshot = dict(schema_version=1, python=sys.version, platform=platform.platform(),
                    packages=sorted(({'name': d.metadata['Name'], 'version': d.version}
                                     for d in importlib.metadata.distributions()), key=lambda d: (d['name'], d['version'])),
                    source_sha256=paths, inputs_sha256=inputs, backend_module=args.backend,
                    backend_source_sha256=sha256(module.__file__) if getattr(module, '__file__', None) else None,
                    backend=metadata, settings={key: getattr(args, key) for key in
                    ('k', 'ks', 'candidate_count', 'seed_count', 'warmup', 'repeats', 'random_seed', 'context_chars', 'retrieval_only')})
    # Round trip ensures JSON compatibility before any measurement starts.
    return json.loads(json.dumps(snapshot, sort_keys=True, allow_nan=False))


def validate_final_protocol(args, questions, warmups, backend, snapshot):
    if args.demo or not args.dataset or len(questions) != 240:
        raise ValueError('final evaluation requires the prepared 240-question study split and a real backend')
    if (args.k, args.ks, args.candidate_count, args.seed_count, args.warmup, args.repeats) != (10, [1, 2, 5, 10], 10, 5, 5, 3):
        raise ValueError('final protocol requires top 10, k=1,2,5,10, five seeds, five dev warmups and three repeats')
    if len(warmups) < 5 or {q['query_id'] for q in questions} & {q['query_id'] for q in warmups}:
        raise ValueError('final and development warmup questions must be disjoint')
    if not all(callable(getattr(backend, name, None)) for name in ('embed_query', 'vector_search_embedding')):
        raise ValueError('final backend must expose embed_query and vector_search_embedding for separate timings')
    metadata = snapshot['backend']
    models = metadata.get('models')
    if (metadata.get('synthetic') is not False or not isinstance(models, list) or not models
            or any(not isinstance(m, dict) or not m.get('name') or not m.get('revision')
                   or m['revision'] in ('main', 'master', 'latest') for m in models)
            or not metadata.get('settings') or not metadata.get('artifacts')):
        raise ValueError('final backend metadata requires synthetic=false, pinned models, settings and hashed local model/graph/index artifacts')
    if not snapshot['backend_source_sha256']:
        raise ValueError('final backend source must be available for hashing')


def write_csv(path, rows):
    with open(path, 'x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--documents')
    parser.add_argument('--questions')
    parser.add_argument('--backend')
    parser.add_argument('--dataset', type=Path, help='prepared HotpotQA study directory')
    parser.add_argument('--split', choices=('handoff', 'dev', 'final'), default='dev')
    parser.add_argument('--warmup-questions', help='development questions in integration JSONL format')
    parser.add_argument('--k', type=positive, default=10, help='maximum retrieved prefix (study: 10)')
    parser.add_argument('--ks', type=positive, nargs='+', default=list(KS))
    parser.add_argument('--candidate-count', type=positive, default=10)
    parser.add_argument('--seed-count', type=positive, default=5)
    parser.add_argument('--warmup', type=nonnegative, default=5, help='number of development questions, each run once')
    parser.add_argument('--repeats', type=positive, default=3)
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--freeze-only', type=Path, help='create a manifest without running final questions')
    parser.add_argument('--manifest', type=Path, help='require an exact match to a previously frozen manifest')
    parser.add_argument('--retrieval-only', action='store_true')
    parser.add_argument('--context-chars', type=positive, default=4000)
    parser.add_argument('--output', default='results')
    args = parser.parse_args(argv)
    args.ks = sorted(set(args.ks))
    if args.k < max(args.ks):
        parser.error('k must cover every --ks prefix (use --ks explicitly for a single-k smoke test)')
    if args.candidate_count < args.k:
        parser.error('candidate-count must be >= k')
    if args.demo:
        if args.documents or args.questions or args.backend or args.dataset:
            parser.error('--demo cannot be combined with input or backend options')
        root = Path(__file__).parent / 'fixtures'
        args.documents, args.questions, args.backend = str(root / 'documents.jsonl'), str(root / 'questions.jsonl'), 'integration.demo'
    elif args.dataset:
        if args.documents or args.questions or args.warmup_questions or not args.backend:
            parser.error('--dataset requires --backend and cannot be combined with explicit input paths')
        args.documents = str(args.dataset / 'documents.jsonl')
        args.questions = str(args.dataset / f'{args.split}_queries.jsonl')
        args.warmup_questions = str(args.dataset / 'dev_queries.jsonl')
    elif not all((args.documents, args.questions, args.backend)):
        parser.error('provide --documents, --questions and --backend, or use --demo')
    if args.dataset:
        documents, questions = load_study(args.dataset, args.split)
        _, warmups = load_study(args.dataset, 'dev')
    else:
        documents, questions = read_jsonl(args.documents), read_jsonl(args.questions)
        warmups = read_jsonl(args.warmup_questions) if args.warmup_questions else questions
    if args.warmup and len(warmups) < args.warmup and not args.demo:
        parser.error('not enough distinct development questions for warmup')
    validate_inputs(documents, warmups)
    docs = validate_inputs(documents, questions)
    setup_start = time.perf_counter()
    module = importlib.import_module(args.backend)
    # Explicit allowlist: never forward evidence, answer or gold fields to a backend.
    backend_documents = [{key: copy.deepcopy(doc[key]) for key in
                          ('doc_id', 'id', 'title', 'text', 'sentences') if key in doc}
                         for doc in documents]
    backend = module.create_backend(backend_documents)
    backend_setup_ms = (time.perf_counter() - setup_start) * 1000
    staged = all(callable(getattr(backend, name, None)) for name in ('embed_query', 'vector_search_embedding'))
    if not (staged or callable(getattr(backend, 'vector_search', None))) or not callable(getattr(backend, 'ppr_search', None)):
        raise ValueError('backend must provide vector retrieval and ppr_search')
    snapshot = freeze_snapshot(args, module, backend)
    if args.split == 'final':
        validate_final_protocol(args, questions, warmups, backend, snapshot)
        if not (args.manifest or args.freeze_only):
            parser.error('freeze settings with --freeze-only PATH before --split final --manifest PATH')
    if args.manifest:
        frozen = json.loads(args.manifest.read_text(encoding='utf-8'))
        if snapshot != frozen:
            raise ValueError('frozen manifest differs from current model/packages/data/code/settings; no queries executed')
    if args.freeze_only:
        with args.freeze_only.open('x', encoding='utf-8') as f:
            f.write(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n')
        print(args.freeze_only)
        return args.freeze_only
    run_dir = Path(args.output) / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {'python': sys.version, 'platform': platform.platform(), 'prompt': PROMPT, 'backend_setup_ms': backend_setup_ms,
                           'timing': 'each method independently embeds/searches; PPR total includes embedding, vector search, uniform seed selection, PPR, document sorting and validation; excludes setup, scoring, generation and file writes; legacy vector_search_ms includes embedding',
                           'demo_is_synthetic': args.demo,
                           'documents_sha256': hashlib.sha256(Path(args.documents).read_bytes()).hexdigest(),
                           'questions_sha256': hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
                           'frozen_snapshot': snapshot, 'frozen_manifest_sha256': sha256(args.manifest) if args.manifest else None}
    config = json.loads(json.dumps(config, default=str))
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    warmup_failures = 0
    rng = random.Random(args.random_seed)
    with open(run_dir / 'warmup.jsonl', 'x', encoding='utf-8') as raw:
        for q in (warmups[:args.warmup] if not args.demo else [warmups[i % len(warmups)] for i in range(args.warmup)]):
            order = ['vector', 'ppr']
            rng.shuffle(order)
            pair = retrieve(backend, q, docs, args.k, args.candidate_count, -1, order, args.seed_count, args.ks)
            warmup_failures += sum(r['status'] != 'ok' for r in pair)
            for row in pair:
                write_jsonl(raw, row)
    config['warmup_failed_attempts'] = warmup_failures
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = []
    answer_inputs = []
    with open(run_dir / 'per_query.jsonl', 'x', encoding='utf-8') as raw, open(run_dir / 'answers.jsonl', 'x', encoding='utf-8') as answers, open(run_dir / 'failed_times.jsonl', 'x', encoding='utf-8') as failures:
        for q in questions:
            for i in range(args.repeats):
                order = ['vector', 'ppr']
                rng.shuffle(order)
                pair = retrieve(backend, q, docs, args.k, args.candidate_count, i, order, args.seed_count, args.ks)
                if i == 0:
                    answer_inputs.append((q, pair))
                for row in pair:
                    rows.append(row)
                    write_jsonl(raw, row)
                    if row['status'] != 'ok':
                        write_jsonl(failures, row)
        if not args.retrieval_only:
            for q, pair in answer_inputs:
                for row in pair:
                    write_jsonl(answers, answer(backend, q, row, docs, args.context_chars))
    query_ids = [q['query_id'] for q in questions]
    gold = {q['query_id']: q['gold_doc_ids'] for q in questions}
    types = {q['query_id']: q.get('type', 'unknown') for q in questions}
    summary, valid = summarize(rows, query_ids, gold, args.repeats, types, args.ks)
    write_csv(run_dir / 'summary.csv', summary)
    diagnostic, _ = summarize_common_success(rows, query_ids, gold, args.repeats)
    write_csv(run_dir / 'diagnostic_common_success.csv', diagnostic)
    with open(run_dir / 'query_summary.jsonl', 'x', encoding='utf-8') as raw:
        for row in summarize_queries(rows, query_ids, gold, args.repeats, types, args.ks):
            write_jsonl(raw, row)
    write_cases(run_dir / 'cases.md', rows, valid, args.repeats, args.demo)
    if args.split == 'final':
        try:
            if freeze_snapshot(args, module, backend) != snapshot:
                raise ValueError('frozen snapshot changed')
        except Exception as exc:
            (run_dir / 'INVALID_RUN.txt').write_text('Frozen inputs/environment changed or could not be verified after execution. Do not report these results.\n', encoding='utf-8')
            raise RuntimeError('frozen environment verification failed after final evaluation; run marked INVALID_RUN') from exc
    if args.demo:
        print('SYNTHETIC DEMO: results are not a real retrieval evaluation.')
    print(run_dir)
    return run_dir


if __name__ == '__main__':
    main()
