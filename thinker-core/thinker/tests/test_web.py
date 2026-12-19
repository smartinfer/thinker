import asyncio
import json
from pathlib import Path

import httpx
import pytest

from thinker import web_read, web_search
from thinker.registry.loader import load_catalog
from thinker.web import SearchHit, SearchResults, WebSearchError

REGISTRY = Path(__file__).resolve().parents[3] / "spec" / "registry.yaml"
ROUTE = next(r for r in load_catalog(REGISTRY)[0].calls if r.call_id == "openai:gpt-4o-mini.chat")
FIRST, SECOND, THIRD = ["https://example.com/" + n for n in ("one", "two", "three")]


def model_response(content):
    return httpx.Response(
        200,
        json={
            "id": "test",
            "model": ROUTE.model_id,
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ],
        },
    )


@pytest.mark.parametrize("provider", ["keenable", "exa"])
def test_discover_then_review_and_fetch(provider):
    paths = []
    selection = {
        "selected": [
            {"index": 2, "reason": "A primary source"},
            {"index": 0, "reason": "A usage example"},
        ]
    }

    def transport(request):
        payload = json.loads(request.content)
        path = request.url.path
        paths.append(path)
        if request.url.host == "api.openai.com":
            assert request.headers["Authorization"] == "Bearer test-openai"
            evidence = json.loads(payload["messages"][1]["content"][0]["text"])
            assert evidence["request"] == "Which primary source explains usage?"
            assert evidence["candidates"][0]["snippet"] == "excerpt"
            return model_response(json.dumps(selection))
        assert request.headers["x-api-key"] == "test-" + provider
        if path.endswith("/search"):
            assert payload["query"] == "short query"
            if provider == "exa":
                assert payload["contents"] == {"highlights": {"maxCharacters": 500}}
            rows = [
                {"url": u, "title": u, "highlights": ["excerpt"], "snippet": "excerpt"}
                for u in (FIRST, FIRST, SECOND, THIRD)
            ]
            return httpx.Response(200, json={"results": rows})
        assert payload["urls"] == [THIRD, FIRST]
        if provider == "exa":
            assert path == "/contents" and payload["text"]
            body = {
                "results": [{"url": FIRST, "text": "page one"}],
                "statuses": [{"id": THIRD, "status": "error", "error": {"tag": "BLOCKED"}}],
            }
        else:
            assert path == "/v1/fetch"
            body = {
                "results": [
                    {"url": FIRST, "content": "page one"},
                    {"url": THIRD, "error": {"code": "BLOCKED"}},
                ]
            }
        return httpx.Response(200, json=body)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            options = {"client": client, "credentials": lambda p: "test-" + p}
            results = await web_search("short query", provider=provider, **options)
            assert len(paths) == 1 and len(results.results) == 3
            saved = SearchResults.model_validate_json(results.model_dump_json())
            pages = await web_read(
                "Which primary source explains usage?", saved, route=ROUTE, max_pages=2, **options
            )
            assert len(paths) == 3
            assert [(p.source.url, p.text, p.error) for p in pages] == [
                (THIRD, None, "BLOCKED"),
                (FIRST, "page one", None),
            ]
            assert pages[0].reason == "A primary source"

    asyncio.run(run())


@pytest.mark.parametrize(
    "content",
    [
        '{"selected":[]}',
        "not json",
        '{"selected":[{"index":9,"reason":"outside"}]}',
        '{"selected":[{"index":0,"reason":"a"},{"index":0,"reason":"b"}]}',
        '{"selected":[{"index":0,"url":"https://other.example","reason":"alternate"}]}',
    ],
)
def test_no_fetch_for_empty_or_invalid_review(content):
    def transport(request):
        assert request.url.host == "api.openai.com"
        return model_response(content)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            opts = {"client": client, "credentials": lambda _: "fixture", "route": ROUTE}
            hits = SearchResults(query="q", provider="exa", results=[])
            assert await web_read("question", hits, **opts) == []
            hits.results.append(SearchHit(url=FIRST))
            if content == '{"selected":[]}':
                assert await web_read("question", hits, **opts) == []
            else:
                with pytest.raises(WebSearchError, match="Relevance model"):
                    await web_read("question", hits, **opts)

    asyncio.run(run())


def test_search_errors():
    async def run():
        with pytest.raises(WebSearchError, match="EXA_API_KEY"):
            await web_search("q", provider="exa", credentials=lambda _: None)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(429, text="private provider details")
            )
        ) as client:
            with pytest.raises(WebSearchError, match="HTTP 429$"):
                await web_search(
                    "q", provider="exa", client=client, credentials=lambda _: "fixture"
                )

    asyncio.run(run())
