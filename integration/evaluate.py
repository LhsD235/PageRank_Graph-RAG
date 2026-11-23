"""Fixed-denominator study scoring and explicitly separate paired diagnostics."""
import statistics

from evaluate_hotpot_retrieval import score_ranking

KS = (1, 2, 5, 10)
METHODS = ('vector', 'ppr')


def percentile(values, p):
    """Linear interpolation on sorted observations (including singleton samples)."""
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * p
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def time_statistics(values, prefix=''):
    values = list(values)
    return {prefix + name: value for name, value in dict(
        count=len(values), mean_ms=statistics.mean(values) if values else None,
        median_ms=statistics.median(values) if values else None,
        iqr_ms=percentile(values, .75) - percentile(values, .25) if values else None,
        p95_ms=percentile(values, .95)).items()}


def index_rows(rows, query_ids, repeats):
    index = {}
    for row in rows:
        key = row['query_id'], row['method'], row['repeat_index']
        if key[0] not in query_ids or key[1] not in METHODS or key[2] not in range(repeats):
            raise ValueError('unexpected evaluation row')
        if key in index:
            raise ValueError('duplicate evaluation row')
        index[key] = row
    return index


def summarize_queries(rows, query_ids, gold_by_query, repeats, types=None, ks=KS):
    """Missing attempts count as zero quality, never as zero elapsed time."""
    index = index_rows(rows, query_ids, repeats)
    summaries = []
    for q in query_ids:
        for method in METHODS:
            attempts = [index.get((q, method, i)) for i in range(repeats)]
            good = [r for r in attempts if r is not None and r['status'] == 'ok']
            times = [r['retrieval_total_ms'] for r in good if r.get('retrieval_total_ms') is not None]
            failed_times = [r['retrieval_total_ms'] for r in attempts
                            if r is not None and r['status'] != 'ok' and r.get('retrieval_total_ms') is not None]
            metrics = {}
            for k in ks:
                scored = [score_ranking(r['retrieved_doc_ids'] if r and r['status'] == 'ok' else [],
                                        gold_by_query[q], k) if gold_by_query[q] else
                          dict(recall=0., precision=0., all_evidence_rate=0.) for r in attempts]
                metrics[str(k)] = {name: statistics.mean(s[name] for s in scored)
                                   for name in ('recall', 'precision', 'all_evidence_rate')}
            # Failed PPR attempts keep any observed seeds in raw rows for diagnostics,
            # but contribute zero to the primary seed-recall score.
            seed_recall = statistics.mean(
                len(set(r.get('seed_doc_ids', [])) & set(gold_by_query[q])) / len(set(gold_by_query[q]))
                if r and r['status'] == 'ok' and gold_by_query[q] else 0. for r in attempts)
            summaries.append(dict(query_id=q, method=method, question_type=(types or {}).get(q, 'unknown'),
                                  measured_attempts=repeats, successful_attempts=len(good),
                                  failed_attempts=repeats-len(good), missing_attempts=sum(r is None for r in attempts),
                                  metrics_at_k=metrics, seed_recall=seed_recall,
                                  query_median_ms=statistics.median(times) if times else None,
                                  successful_times_ms=times, failed_times_ms=failed_times))
    return summaries


def summarize(rows, query_ids, gold_by_query, repeats, types=None, ks=KS):
    per_query = summarize_queries(rows, query_ids, gold_by_query, repeats, types, ks)
    summaries = []
    for method in METHODS:
        for category in ('all', *sorted({r['question_type'] for r in per_query} - {'all'})):
            selected = [r for r in per_query if r['method'] == method and
                        (category == 'all' or r['question_type'] == category)]
            if not selected:
                continue
            timing = time_statistics((r['query_median_ms'] for r in selected if r['query_median_ms'] is not None),
                                     'query_median_')
            failure_timing = time_statistics((t for r in selected for t in r['failed_times_ms']), 'failed_attempt_')
            for k in ks:
                summaries.append(dict(
                    method=method, question_type=category, k=k, total_queries=len(selected),
                    successful_queries=sum(r['failed_attempts'] == 0 for r in selected),
                    failed_queries=sum(r['failed_attempts'] > 0 for r in selected),
                    successful_attempts=sum(r['successful_attempts'] for r in selected),
                    failed_attempts=sum(r['failed_attempts'] for r in selected),
                    missing_attempts=sum(r['missing_attempts'] for r in selected),
                    mean_recall=statistics.mean(r['metrics_at_k'][str(k)]['recall'] for r in selected),
                    mean_precision=statistics.mean(r['metrics_at_k'][str(k)]['precision'] for r in selected),
                    all_evidence_rate=statistics.mean(r['metrics_at_k'][str(k)]['all_evidence_rate'] for r in selected),
                    mean_seed_recall=statistics.mean(r['seed_recall'] for r in selected), **timing, **failure_timing))
    _, valid = summarize_common_success(rows, query_ids, gold_by_query, repeats)
    return summaries, valid


def recall_at_k(retrieved_doc_ids, gold_doc_ids, k):
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError('k must be a positive integer')
    gold = set(gold_doc_ids)
    if not gold:
        return None
    return len(set(list(dict.fromkeys(retrieved_doc_ids))[:k]) & gold) / len(gold)


def summarize_common_success(rows, query_ids, gold_by_query, repeats):
    """DIAGNOSTIC ONLY: original common-success intersection, not study quality."""
    methods = ('vector', 'ppr')
    index = {(r['query_id'], r['method'], r['repeat_index']): r for r in rows}
    valid = [q for q in query_ids if gold_by_query[q] and all(
        (r := index.get((q, m, i))) is not None and r['status'] == 'ok' and r['recall_at_k'] is not None
        for m in methods for i in range(repeats))]
    summaries = []
    for method in methods:
        own = [r for r in rows if r['method'] == method]
        success_queries = sum(all((r := index.get((q, method, i))) is not None and r['status'] == 'ok'
                                  for i in range(repeats)) for q in query_ids)
        recalls = [statistics.mean(index[q, method, i]['recall_at_k'] for i in range(repeats)) for q in valid]
        times = [statistics.median(index[q, method, i]['retrieval_total_ms'] for i in range(repeats)) for q in valid]
        summaries.append(dict(scope='diagnostic_common_success_only', method=method, total_queries=len(query_ids), no_gold_queries=sum(not gold_by_query[q] for q in query_ids),
                              successful_queries=success_queries, failed_queries=len(query_ids)-success_queries,
                              successful_attempts=sum(r['status'] == 'ok' for r in own),
                              failed_attempts=len(query_ids)*repeats-sum(r['status'] == 'ok' for r in own),
                              common_valid_queries=len(valid), mean_recall=statistics.mean(recalls) if recalls else None,
                              mean_query_median_ms=statistics.mean(times) if times else None))
    return summaries, valid
