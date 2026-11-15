"""Synthetic deterministic backend; it is not a retrieval model."""

class DemoBackend:
    def vector_search(self, question, candidate_count):
        return [{'doc_id': doc, 'score': score} for doc, score in [('A', 0.9), ('B', 0.7), ('C', 0.4)]][:candidate_count]

    def ppr_search(self, candidates, k):
        return {'results': [{'doc_id': doc, 'score': score} for doc, score in [('B', 0.6), ('C', 0.3), ('A', 0.1)]][:k], 'converged': True, 'iterations': 3}

    def generate_answer(self, question, context, prompt):
        if not context:
            return {'answer': 'Synthetic demo: no context.', 'citations': []}
        doc_id = context[0]['doc_id']
        return {'answer': f'Synthetic demo answer [{doc_id}]', 'citations': [doc_id]}


def create_backend(documents):
    return DemoBackend()
