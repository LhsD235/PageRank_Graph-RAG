"""Recall and paired summaries for the integration experiment."""
import statistics


def recall_at_k(retrieved_doc_ids, gold_doc_ids, k):
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError('k must be a positive integer')
    gold = set(gold_doc_ids)
    if not gold:
        return None
    return len(set(list(dict.fromkeys(retrieved_doc_ids))[:k]) & gold) / len(gold)


def summarize(rows, query_ids, gold_by_query, repeats):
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
        summaries.append(dict(method=method, total_queries=len(query_ids), no_gold_queries=sum(not gold_by_query[q] for q in query_ids),
                              successful_queries=success_queries, failed_queries=len(query_ids)-success_queries,
                              successful_attempts=sum(r['status'] == 'ok' for r in own),
                              failed_attempts=len(query_ids)*repeats-sum(r['status'] == 'ok' for r in own),
                              common_valid_queries=len(valid), mean_recall=statistics.mean(recalls) if recalls else None,
                              mean_query_median_ms=statistics.mean(times) if times else None))
    return summaries, valid
