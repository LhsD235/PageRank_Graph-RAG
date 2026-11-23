"""Real CPU MiniLM retrieval and document/entity PPR for integration.run."""
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path

import numpy as np

from study_graph_ppr import DocumentEntityPPR

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / 'study-models.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def token_windows(ids, size=254):
    """Non-overlapping content-token windows; specials are added afterwards."""
    return [ids[start:start + size] for start in range(0, len(ids), size)] or [[]]


def combine_windows(vectors, token_counts):
    vectors = np.asarray(vectors, dtype=np.float64)
    counts = np.asarray(token_counts, dtype=np.float64)
    if vectors.ndim != 2 or counts.shape != (len(vectors),) or (counts <= 0).any():
        raise ValueError('invalid window vectors or content-token weights')
    value = np.average(vectors, axis=0, weights=counts)
    norm = np.linalg.norm(value)
    return value / norm if norm else value


def document_rows(documents):
    """Explicit ID-preserving conversion; do not copy gold or other fields."""
    result, seen = [], set()
    for row in documents:
        doc_id = row.get('doc_id', row.get('id'))
        if 'id' in row and 'doc_id' in row and row['id'] != row['doc_id']:
            raise ValueError('conflicting document IDs')
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id != doc_id.strip() or doc_id in seen:
            raise ValueError('missing, invalid or duplicate document ID')
        text = row.get('text')
        if text is None and isinstance(row.get('paragraphs'), list):
            if any(not isinstance(p.get('text'), str) for p in row['paragraphs']):
                raise ValueError('invalid paragraph text')
            text = '\n'.join(p['text'] for p in row['paragraphs'])
        if not isinstance(text, str):
            raise ValueError('document text is required')
        seen.add(doc_id)
        result.append({'doc_id': doc_id, 'text': text})
    if not result:
        raise ValueError('documents must not be empty')
    return sorted(result, key=lambda row: row['doc_id'])


def write_stable(path, content):
    if not path.exists() or path.read_bytes() != content:
        path.write_bytes(content)


def npy_bytes(array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


class StudyBackend:
    def __init__(self, documents):
        import torch
        import spacy
        import en_core_web_sm
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, AutoModel

        self.documents = document_rows(documents)
        self.document_ids = [row['doc_id'] for row in self.documents]
        self.lock = json.loads(LOCK.read_text(encoding='utf-8'))
        revision = self.lock['embedding_revision']
        if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('model revision must be an immutable commit SHA')
        if importlib.metadata.version('en-core-web-sm') != self.lock['entity_version']:
            raise ValueError('spaCy model version differs from study-models.json')
        self.model_path = Path(snapshot_download(self.lock['embedding_model'], revision=revision,
                                                local_files_only=True,
                                                allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json',
                                                                'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt']))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True,
                                              use_safetensors=True).to('cpu').eval()
        if self.model.config.model_type != 'bert' or self.tokenizer.cls_token_id is None or self.tokenizer.sep_token_id is None:
            raise ValueError('this window encoder requires the pinned BERT MiniLM tokenizer')
        torch.set_num_threads(2)
        self.torch = torch
        corpus = json.dumps(self.documents, ensure_ascii=False, sort_keys=True).encode('utf-8')
        identity = corpus + LOCK.read_bytes() + Path(__file__).read_bytes() + (ROOT / 'study_graph_ppr.py').read_bytes()
        self.cache = ROOT / '.study-cache' / hashlib.sha256(identity).hexdigest()
        self.cache.mkdir(parents=True, exist_ok=True)
        index = self.cache / 'vectors.npy'
        digest_path = self.cache / 'vectors.sha256'
        if index.exists() and digest_path.exists():
            if sha256(index) != digest_path.read_text().strip():
                raise ValueError('document vector cache hash mismatch')
            self.vectors = np.load(index, allow_pickle=False)
        else:
            print('Building real document embeddings:', len(self.documents), flush=True)
            self.vectors = self.encode_texts([row['text'] for row in self.documents])
            index.write_bytes(npy_bytes(self.vectors))
            digest_path.write_text(sha256(index), encoding='ascii')
        if self.vectors.shape != (len(self.documents), self.model.config.hidden_size) or not np.isfinite(self.vectors).all():
            raise ValueError('invalid cached vector matrix')
        if not np.allclose(np.linalg.norm(self.vectors, axis=1), 1., atol=1e-6):
            raise ValueError('document vectors must be L2 normalized')
        # Real NER over document text only. Never query/gold-based graph edges.
        nlp = spacy.load('en_core_web_sm', disable=['parser', 'lemmatizer'])
        memberships_path = self.cache / 'entities.json'
        entity_digest = self.cache / 'entities.sha256'
        if memberships_path.exists() and entity_digest.exists():
            if sha256(memberships_path) != entity_digest.read_text().strip():
                raise ValueError('entity cache hash mismatch')
            entities = json.loads(memberships_path.read_text(encoding='utf-8'))
        else:
            print('Extracting real spaCy entities:', len(self.documents), flush=True)
            entities = [[e.text for e in doc.ents]
                        for doc in nlp.pipe([r['text'] for r in self.documents], batch_size=32)]
            memberships_path.write_text(json.dumps(entities, ensure_ascii=False), encoding='utf-8')
            entity_digest.write_text(sha256(memberships_path), encoding='ascii')
        if len(entities) != len(self.documents):
            raise ValueError('entity cache count mismatch')
        # Constructor consumes documents in sorted-ID order.
        entity_stream = iter(entities)
        self.graph = DocumentEntityPPR(self.documents, lambda _: next(entity_stream))
        graph = self.graph
        for name, array in (('graph-data', graph.incoming.data), ('graph-indices', graph.incoming.indices),
                            ('graph-indptr', graph.incoming.indptr), ('graph-dangling', graph.dangling)):
            write_stable(self.cache / (name + '.npy'), npy_bytes(array))
        write_stable(self.cache / 'ids.json', json.dumps({'documents': graph.document_ids,
                     'entities': graph.entity_index}, sort_keys=True, ensure_ascii=False).encode('utf-8'))
        self.artifact_paths = sorted(p for p in self.model_path.rglob('*') if p.is_file())
        self.artifact_paths += sorted(p for p in Path(en_core_web_sm.__file__).parent.rglob('*')
                                      if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
        self.artifact_paths += sorted(p for p in self.cache.iterdir() if p.is_file()) + [LOCK]

    def encode_texts(self, texts):
        """Model-card masked mean pooling, content-weighted windows, final L2."""
        all_features, owners, counts = [], [], []
        for owner, text in enumerate(texts):
            ids = self.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']
            if not ids:
                raise ValueError('text must contain at least one token')
            for window in token_windows(ids):
                all_features.append({'input_ids': [self.tokenizer.cls_token_id] + window + [self.tokenizer.sep_token_id]})
                owners.append(owner)
                counts.append(len(window))
        vectors = []
        torch = self.torch
        for start in range(0, len(all_features), 32):
            batch = self.tokenizer.pad(all_features[start:start + 32], padding=True, return_tensors='pt')
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors.extend(pooled.cpu().numpy())
        vectors, owners, counts = np.asarray(vectors), np.asarray(owners), np.asarray(counts)
        return np.asarray([combine_windows(vectors[owners == i], counts[owners == i])
                           for i in range(len(texts))])

    def embed_query(self, question):
        # Recomputed on every call; no query embedding/search result cache.
        return self.encode_texts([question])[0]

    def vector_search_embedding(self, embedding, candidate_count):
        if type(candidate_count) is not int or candidate_count < 1:
            raise ValueError('candidate_count must be positive')
        embedding = np.asarray(embedding)
        if embedding.shape != (self.vectors.shape[1],) or not np.isfinite(embedding).all():
            raise ValueError('invalid query embedding')
        scores = self.vectors @ embedding
        ordered = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.document_ids[i]))
        return [{'doc_id': self.document_ids[i], 'score': float(scores[i])} for i in ordered[:candidate_count]]

    def ppr_search(self, seeds, k):
        return self.graph.ppr_search(seeds, k)

    def experiment_metadata(self):
        return {'synthetic': False,
                'models': [{'name': self.lock['embedding_model'], 'revision': self.lock['embedding_revision']},
                           {'name': 'en_core_web_sm', 'revision': self.lock['entity_version']}],
                'graph_statistics': {'documents': len(self.graph.document_ids),
                                     'entities': len(self.graph.entity_index),
                                     'directed_edges': self.graph.incoming.nnz,
                                     'dangling_nodes': int(self.graph.dangling.sum())},
                'settings': {'device': 'cpu', 'query_cache': False, 'torch_threads': 2,
                             'graph': 'document_entity_bipartite', 'entity_matching': 'normalized_exact',
                             'entity_normalization': 'NFKC_casefold_whitespace',
                             'damping': .85, 'dangling': 'uniform_all_nodes', 'dtype': 'float64',
                             'tolerance': 1e-10, 'max_iterations': 1000, 'window_content_tokens': 254,
                             'window_overlap': 0, 'pooling': 'masked_mean_including_specials',
                             'window_aggregation': 'content_token_weighted_mean_then_l2'},
                'artifacts': {str(p.resolve()): sha256(p) for p in self.artifact_paths}}


def create_backend(documents):
    return StudyBackend(documents)
