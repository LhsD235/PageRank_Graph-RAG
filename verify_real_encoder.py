"""Check the installed real encoder against model-card pooling and long tails."""
import json
from pathlib import Path

import numpy as np

from study_backend import create_backend


def verify():
    root = Path(__file__).resolve().parent
    documents = [json.loads(line) for line in (root / 'data/hotpotqa_study/documents.jsonl').read_text(encoding='utf-8').splitlines()]
    backend = create_backend(documents)
    text = 'This is a short sentence about plate tectonics.'
    encoded = backend.tokenizer([text], padding=True, truncation=False, return_tensors='pt')
    with backend.torch.inference_mode():
        hidden = backend.model(**encoded).last_hidden_state
        mask = encoded['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        reference = ((hidden * mask).sum(1) / mask.sum(1))[0].cpu().numpy().astype(np.float64)
    reference /= np.linalg.norm(reference)
    actual = backend.embed_query(text)
    np.testing.assert_allclose(actual, reference, atol=1e-6)
    prefix = 'cat ' * 254
    tails = backend.encode_texts([prefix + 'dog ' * 100, prefix + 'moon ' * 100])
    assert np.linalg.norm(tails[0] - tails[1]) > .001, 'long-input tail was lost'
    np.testing.assert_allclose(np.linalg.norm(tails, axis=1), [1., 1.], atol=1e-8)
    first = backend.vector_search_embedding(backend.embed_query(text), 10)
    second = backend.vector_search_embedding(backend.embed_query(text), 10)
    assert first == second, 'repeated real query changed rankings or scores'
    report = {'passed': True, 'short_input_matches_model_card_pooling': True,
              'long_input_tail_changes_embedding': True, 'repeated_query_identical': True,
              'embedding_dimension': int(actual.size),
              'graph_statistics': backend.experiment_metadata()['graph_statistics']}
    output = root / 'results' / 'real-encoder-verification.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    verify()
