"""Study document/entity PPR. Independent of the historical link pilot."""
import math
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix


def normalize_entity(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def spacy_extractor():
    """Load the real model explicitly; never substitute synthetic entities."""
    import spacy
    nlp = spacy.load('en_core_web_sm')

    def extract(text):
        return [entity.text for entity in nlp(text).ents]

    return extract


class DocumentEntityPPR:
    def __init__(self, documents, extract_entities, damping=.85,
                 tolerance=1e-10, max_iterations=1000):
        if not math.isfinite(damping) or not 0 <= damping < 1:
            raise ValueError('damping must be in [0, 1)')
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('tolerance must be finite and positive')
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError('max_iterations must be a positive integer')
        self.damping, self.tolerance = damping, tolerance
        self.max_iterations = max_iterations
        texts = {}
        for doc in documents:
            # Only explicit document fields are consumed. No gold/query data.
            doc_id, text = doc.get('doc_id', doc.get('id')), doc.get('text')
            if 'doc_id' in doc and 'id' in doc and doc['doc_id'] != doc['id']:
                raise ValueError('conflicting document IDs')
            if not isinstance(doc_id, str) or not doc_id.strip() or doc_id != doc_id.strip():
                raise ValueError('missing or invalid document ID')
            if doc_id in texts:
                raise ValueError('duplicate document ID: ' + doc_id)
            if not isinstance(text, str):
                raise ValueError('document text must be a string')
            texts[doc_id] = text
        if not texts:
            raise ValueError('documents must not be empty')
        self.document_ids = sorted(texts)
        self.document_index = {key: i for i, key in enumerate(self.document_ids)}
        memberships = {}
        for key in self.document_ids:
            memberships[key] = {normalized for entity in extract_entities(texts[key])
                                if (normalized := normalize_entity(entity))}
        entities = sorted(set().union(*memberships.values()))
        # Separate maps prevent collisions between document IDs and entity names.
        self.entity_index = {key: len(texts) + i for i, key in enumerate(entities)}
        n = len(texts) + len(entities)
        sources, targets = [], []
        for key in self.document_ids:
            for entity in sorted(memberships[key]):
                d, e = self.document_index[key], self.entity_index[entity]
                sources.extend((d, e))
                targets.extend((e, d))
        sources = np.asarray(sources, dtype=int)
        targets = np.asarray(targets, dtype=int)
        degrees = np.bincount(sources, minlength=n)
        self.incoming = csr_matrix((1. / degrees[sources], (targets, sources)), shape=(n, n))
        self.dangling = degrees == 0

    def ppr_search(self, seeds, k):
        """integration.run interface: selected uniform seeds -> ranked documents."""
        if type(k) is not int or k < 1:
            raise ValueError('k must be a positive integer')
        if not seeds:
            raise ValueError('at least one seed is required')
        seed_ids = [seed['doc_id'] for seed in seeds]
        if len(seed_ids) != len(set(seed_ids)):
            raise ValueError('duplicate seed ID')
        if any(key not in self.document_index for key in seed_ids):
            raise ValueError('unknown seed ID')
        if any(isinstance(seed.get('score'), bool)
               or not isinstance(seed.get('score'), (int, float))
               or not math.isfinite(seed['score'])
               or not math.isclose(seed['score'], 1 / len(seeds), rel_tol=1e-10, abs_tol=1e-12)
               for seed in seeds):
            raise ValueError('expected uniform seed probabilities summing to 1')
        n = self.incoming.shape[0]
        restart = np.zeros(n, dtype=np.float64)
        restart[[self.document_index[key] for key in seed_ids]] = 1 / len(seed_ids)
        rank = restart.copy()
        for iteration in range(1, self.max_iterations + 1):
            following = self.damping * (self.incoming @ rank
                        + rank[self.dangling].sum() / n) + (1 - self.damping) * restart
            if np.abs(following - rank).sum() < self.tolerance:
                ranked = sorted(({'doc_id': key, 'score': float(following[i])}
                                 for i, key in enumerate(self.document_ids)),
                                key=lambda row: (-row['score'], row['doc_id']))
                return {'results': ranked[:k], 'converged': True,
                        'iterations': iteration, 'seed_doc_ids': seed_ids,
                        'rank_mass': float(following.sum())}
            rank = following
        raise RuntimeError('Personalized PageRank did not converge')


class PPRBackendAdapter:
    """Attach member 1's vector backend to member 2's real graph search.

    Member 3's create_backend(documents) can return this adapter. The supplied
    vector backend must implement embed_query and vector_search_embedding.
    """
    def __init__(self, vector_backend, graph_search):
        for method in ('embed_query', 'vector_search_embedding'):
            if not callable(getattr(vector_backend, method, None)):
                raise ValueError('vector backend missing ' + method)
        self.vector_backend, self.graph_search = vector_backend, graph_search

    def embed_query(self, question):
        return self.vector_backend.embed_query(question)

    def vector_search_embedding(self, embedding, candidate_count):
        rows = self.vector_backend.vector_search_embedding(embedding, candidate_count)
        ids = [row['doc_id'] for row in rows]
        if len(ids) != len(set(ids)) or any(key not in self.graph_search.document_index for key in ids):
            raise ValueError('duplicate or unknown vector result ID')
        return rows

    def ppr_search(self, seeds, k):
        return self.graph_search.ppr_search(seeds, k)
