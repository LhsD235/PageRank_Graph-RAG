"""Download a pinned model once. Retrieval itself is offline."""
import json
import importlib.metadata
from pathlib import Path


def main():
    from huggingface_hub import HfApi, snapshot_download
    target = Path(__file__).resolve().parent / 'study-models.json'
    if target.exists():
        lock = json.loads(target.read_text(encoding='utf-8'))
    else:
        model = 'sentence-transformers/all-MiniLM-L6-v2'
        lock = {'embedding_model': model, 'embedding_revision': HfApi().model_info(model).sha,
                'entity_version': importlib.metadata.version('en-core-web-sm')}
        target.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8')
    if importlib.metadata.version('en-core-web-sm') != lock['entity_version']:
        raise ValueError('installed entity model differs from lock')
    path = snapshot_download(lock['embedding_model'], revision=lock['embedding_revision'],
                             allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json',
                                             'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt'])
    print(path)
    print(target)


if __name__ == '__main__':
    main()
