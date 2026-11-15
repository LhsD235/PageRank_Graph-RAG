"""Build a HotpotQA pilot with links from the current English Wikipedia."""

import argparse
import json
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from prepare_datasets import ROOT, export, read_jsonl


def get_links(titles):
    params = {
        "action": "query", "prop": "links", "plnamespace": 0, "pllimit": "max",
        "redirects": 1, "format": "json", "formatversion": 2, "titles": "|".join(titles),
    }
    links, aliases, found = defaultdict(set), {}, set()
    continuation = {}
    while True:
        request = Request(
            "https://en.wikipedia.org/w/api.php?" + urlencode(params | continuation),
            headers={"User-Agent": "PageRankGraphRAG/1.0 (academic retrieval pilot)"},
        )
        try:
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
        except HTTPError as error:
            if error.code != 429:
                raise
            retry_after = error.headers.get("Retry-After", "60")
            if not retry_after.isdecimal() or int(retry_after) > 60:
                raise
            time.sleep(max(5, int(retry_after)))
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
        query = result["query"]
        for change in query.get("normalized", []) + query.get("redirects", []):
            aliases[change["from"]] = change["to"]
        for page in query["pages"]:
            if not page.get("missing") and page.get("ns") == 0:
                found.add(page["title"])
                links[page["title"]].update(link["title"] for link in page.get("links", []))
        continuation = result.get("continue")
        time.sleep(1)
        if not continuation:
            return links, aliases, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=100)
    args = parser.parse_args()
    base = ROOT / "prepared/hotpotqa"
    bridge = [q for q in read_jsonl(base / "eval_questions.jsonl") if q["type"] == "bridge"]
    questions = random.Random(7).sample(bridge, args.questions)
    titles = sorted({title for q in questions for title in q["candidate_document_ids"]})
    set_titles = set(titles)
    documents = [doc for doc in read_jsonl(base / "documents.jsonl") if doc["id"] in set_titles]
    links, aliases, found = defaultdict(set), {}, set()
    for offset in range(0, len(titles), 25):
        batch_links, batch_aliases, batch_found = get_links(titles[offset:offset + 25])
        for source, targets in batch_links.items():
            links[source].update(targets)
        aliases.update(batch_aliases)
        found.update(batch_found)

    def canonical(title):
        while title in aliases and aliases[title] != title:
            title = aliases[title]
        return title

    lookup = defaultdict(set)
    for title in titles:
        lookup[canonical(title)].add(title)
    edges = {
        (source, target)
        for source in titles
        for linked in links[canonical(source)]
        for target in lookup.get(canonical(linked), ())
        if canonical(source) != canonical(target)
    }
    export("hotpotqa_live_links", (documents, questions, edges, {
        "link_source": "Current English Wikipedia MediaWiki API (namespace 0, page-level links)",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "sample_seed": 7,
        "matched_documents": sum(canonical(title) in found for title in titles),
        "unmatched_titles": [title for title in titles if canonical(title) not in found],
    }))


if __name__ == "__main__":
    main()
