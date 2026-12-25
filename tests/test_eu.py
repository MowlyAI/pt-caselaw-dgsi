"""The API under /eu only asks models that run in Europe, and every other address asks and
answers as before."""
import asyncio
import json
import unittest
from unittest import mock

import httpx

from api import main
from api.eu import EuAddress

GLOBAL = ("https://openrouter.ai/api/v1", "Bearer key")
EUROPE = ("https://eu.openrouter.ai/api/v1", "Bearer eu-key")
VOYAGE, COHERE = main.RERANK_MODELS
CT_12A = {"law": "Código do Trabalho", "article": "12.º-A", "reason": "r"}


def _answer(content):
    return {"choices": [{"message": {"content": content}}]}


class FakeOpenRouter:
    """Answers every model and keeps what was asked: (address, key, path, model)."""

    def __init__(self):
        self.asked = []
        self.bodies = []
        self.busy = set()

    async def post(self, url, json, headers, timeout=None):
        base, path = url.split("/v1/")
        request = httpx.Request("POST", url)
        self.asked.append(((base + "/v1", headers["Authorization"]), path, json["model"]))
        self.bodies.append(json)
        await asyncio.sleep(0)
        if (base + "/v1", json["model"]) in self.busy:
            return httpx.Response(429, request=request)
        return httpx.Response(200, json=self.reply(path, json), request=request)

    def reply(self, path, body):
        if path == "embeddings":
            return {"data": [{"index": i, "embedding": [0.1]} for i, _ in enumerate(body["input"])]}
        if path == "rerank":  # the last one first
            return {"results": [{"index": i} for i in reversed(range(len(body["documents"])))]}
        schema = body.get("response_format", {}).get("json_schema", {}).get("name")
        if schema == "query_expansion":
            return _answer(json.dumps({"reformulacoes": ["outra frase"], "palavras_chave": [["rescisão"]]}))
        if schema:
            return _answer(json.dumps({"citations": [CT_12A]}))
        return _answer("CT art. 12-A")


class EuAddressTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.models = FakeOpenRouter()
        self.words = []  # what the full-text search looked for
        self.laws = []
        docs = {d: {"doc_id": d, "url": "u", "court_short": "STJ"} for d in ("a", "b", "v")}

        async def search_fts(q, limit, filters=None):
            self.words.append(q)
            return [("a", 0.9), ("b", 0.5)]

        async def vector_query(emb_lit, field, limit, filters):
            return [("v", 0.9)]

        async def fetch_docs(doc_ids):
            return {d: docs[d] for d in doc_ids}

        async def similar_laws(sql, *params):
            return [{"law": "Código Civil", "article": "1.º", "citation_text": "CC art. 1.º", "doc_count": 3, "sim": 0.5}]

        async def fetch_by_law(refs, *args, **kwargs):
            self.laws.append(refs)
            return [docs["a"], docs["b"]]

        pool = mock.MagicMock()
        pool.acquire.return_value.__aenter__.return_value.fetch = similar_laws
        for patch in (
            mock.patch.multiple(
                main, http_client=self.models, db_pool=pool, OPENROUTER_API_KEY="key",
                OPENROUTER_EU_API_KEY="eu-key", QUERY_EXPANSION=False, _search_fts=search_fts,
                _vector_query=vector_query, _fetch_docs=fetch_docs, _fetch_legislation_documents=fetch_by_law,
            ),
            mock.patch.dict(main._rerank_cooldown_until, clear=True),
            mock.patch.dict(main._eu_rerank_cooldown_until, clear=True),
            mock.patch.multiple(main, RERANK_BACKOFF_BASE_SECONDS=0, RERANK_MAX_RETRY_DELAY_SECONDS=0),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def ask(self, path, **body):
        response = await self.client.post(path, json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def ids(self, answer):
        return [r["doc_id"] for r in answer["results"]]

    async def test_words_find_the_decisions_and_a_european_model_orders_them(self):
        for mode in ("blend", "question"):
            answer = await self.ask("/eu/search", q_semantic="pergunta", q_keywords=["despedimento"], rerank_mode=mode)
            self.assertEqual(self.ids(answer), ["b", "a"])
            self.assertEqual(answer["sources_used"], ["fts"])
        self.assertEqual(self.words, ["despedimento"] * 2)
        self.assertEqual(self.models.asked, [(EUROPE, "rerank", COHERE)] * 2)
        self.assertEqual([b["query"].splitlines()[-1] for b in self.models.bodies],
                         ["Termos jurídicos essenciais: despedimento", "Consulta: pergunta"])

    async def test_a_search_that_only_has_a_question_looks_for_its_words(self):
        no_fts = {"fts": 0}
        for body in (
            {"q_semantic": "pergunta", "weights": no_fts},
            {"q_semantic_fields": {"embedding_context": "pergunta"}, "weights": no_fts},
            {"q_semantic": "pergunta"},
        ):
            self.assertEqual(self.ids(await self.ask("/eu/search", **body)), ["b", "a"])
        self.assertEqual(self.words, ["pergunta"] * 3)
        self.assertEqual({asked[0] for asked in self.models.asked}, {EUROPE})

    async def test_a_search_without_words_is_refused(self):
        none = dict.fromkeys(main.ALL_SOURCES, 0)
        for body in ({}, {"q_semantic": "pergunta", "q_keywords": ["a"], "weights": none}):
            for path in ("/search", "/eu/search"):
                self.assertEqual((await self.client.post(path, json=body)).status_code, 400)
        self.assertEqual(self.models.asked, [])

    async def test_other_wordings_come_from_europe_too(self):
        with mock.patch.object(main, "QUERY_EXPANSION", True):
            await self.ask("/eu/search", q_semantic="pergunta", q_keywords=["despedimento"])
        self.assertEqual(self.words, ["despedimento", "rescisão"])
        self.assertEqual(self.models.asked, [
            (EUROPE, "chat/completions", main.QUERY_EXPANSION_MODEL), (EUROPE, "rerank", COHERE)])

    async def test_the_legislation_searches_ask_europe(self):
        for path, body in (("", {"articles": ["artigo 12-A do código do trabalho"]}), ("/semantic", {"q": "plataformas"})):
            self.assertEqual(self.ids(await self.ask(f"/eu/search/legislation{path}", **body)), ["b", "a"])
            self.assertEqual(self.laws.pop(), [("Código do Trabalho", "12.º-A")])
            self.assertEqual(self.models.asked,
                             [(EUROPE, "chat/completions", main.LLM_MODEL), (EUROPE, "rerank", COHERE)])
            self.models.asked.clear()

    async def test_nobody_is_asked_without_a_european_key(self):
        with mock.patch.multiple(main, OPENROUTER_EU_API_KEY=None, QUERY_EXPANSION=True):
            self.assertEqual(self.ids(await self.ask("/eu/search", q_semantic="p", q_keywords=["x"])), ["a", "b"])
            answer = await self.ask("/eu/search/legislation", articles=["CT art. 12-A"])
            self.assertEqual(self.ids(answer), ["a", "b"])
            self.assertEqual(self.laws, [[("Código do Trabalho", "12.º-A")]])
            answer = await self.ask("/eu/search/legislation/semantic", q="plataformas")
            self.assertEqual((answer["candidates"], answer["results"]), ([], []))
        self.assertEqual(self.models.asked, [])

    async def test_the_normal_address_asks_the_same_models(self):
        answer = await self.ask("/search", q_semantic="pergunta", q_keywords=["despedimento"], rerank_mode="question")
        self.assertEqual(self.ids(answer), ["b", "a", "v"])
        self.assertEqual(answer["sources_used"], list(main.ALL_SOURCES))
        self.assertEqual(self.models.asked,
                         [(GLOBAL, "embeddings", main.EMBEDDING_MODEL), (GLOBAL, "rerank", VOYAGE)])
        self.models.asked.clear()
        await self.ask("/search/legislation", articles=["artigo 12-A do código do trabalho"])
        self.assertEqual(self.models.asked,
                         [(GLOBAL, "chat/completions", main.LLM_MODEL), (GLOBAL, "rerank", VOYAGE)])
        self.models.asked.clear()
        answer = await self.ask("/search/legislation/semantic", q="plataformas")
        self.assertEqual([c["law"] for c in answer["candidates"]], ["Código Civil", "Código do Trabalho"])
        self.assertEqual(self.models.asked, [
            (GLOBAL, "embeddings", main.EMBEDDING_MODEL), (GLOBAL, "chat/completions", main.LLM_MODEL),
            (GLOBAL, "rerank", VOYAGE)])

    async def test_a_busy_model_only_waits_at_its_own_address(self):
        self.models.busy = {(EUROPE[0], COHERE)}
        for _ in range(2):
            self.assertEqual(self.ids(await self.ask("/eu/search", q_semantic="p", q_keywords=["x"])), ["a", "b"])
        self.assertEqual(self.models.asked, [(EUROPE, "rerank", COHERE)] * main.RERANK_MAX_ATTEMPTS)
        self.assertEqual(main._rerank_cooldown_until, {})

        self.models.busy = {(GLOBAL[0], VOYAGE), (GLOBAL[0], COHERE)}
        main._eu_rerank_cooldown_until.clear()
        await self.ask("/search", q_semantic="p", q_keywords=["x"])
        self.assertEqual(set(main._rerank_cooldown_until), {VOYAGE, COHERE})
        self.assertEqual(self.ids(await self.ask("/eu/search", q_semantic="p", q_keywords=["x"])), ["b", "a"])

    async def test_searches_at_the_same_time_keep_to_their_address(self):
        await asyncio.gather(*(
            self.ask(f"{'/eu' if i % 2 else ''}/search", q_semantic=f"pergunta {i}", q_keywords=["x"],
                     rerank_mode="question")
            for i in range(20)
        ))
        reranks = [(asked[0], body["query"]) for asked, body in zip(self.models.asked, self.models.bodies)
                   if asked[1] == "rerank"]
        self.assertCountEqual(reranks, [(EUROPE if i % 2 else GLOBAL, f"Consulta: pergunta {i}") for i in range(20)])

    async def test_the_functions_behind_the_searches_keep_to_europe_too(self):
        async def searches(*_):
            with self.assertRaises(RuntimeError):
                await main.embed_texts(["pergunta"])
            await main._llm_rerank_legislation("pergunta", [{"citation_text": "CC art. 1.º", "sim": 0.5}])

        await EuAddress(searches)({}, None, None)
        self.assertEqual(self.models.asked, [(EUROPE, "chat/completions", main.LLM_MODEL)])

    async def test_the_rest_answers_the_same(self):
        for path in ("/", "/health", "/judges", "/search", "/nothing"):
            there, here = await self.client.get(f"/eu{path}"), await self.client.get(path)
            self.assertEqual((there.status_code, there.json()), (here.status_code, here.json()), path)

    async def test_the_description_of_the_api_does_not_change(self):
        # First under /eu: some versions of FastAPI would add it to the description of every address.
        for page in ("openapi.json", "docs", "redoc"):
            self.assertEqual((await self.client.get(f"/eu/{page}")).status_code, 404)
        description = (await self.client.get("/openapi.json")).json()
        self.assertNotIn("servers", description)
        self.assertEqual([p for p in description["paths"] if p.startswith("/eu")], [])
        # Every endpoint in it also answers under /eu: 405 is about the method, not the address.
        for path in description["paths"]:
            self.assertEqual((await self.client.request("OPTIONS", f"/eu{path}")).status_code, 405, path)


if __name__ == "__main__":
    unittest.main()
