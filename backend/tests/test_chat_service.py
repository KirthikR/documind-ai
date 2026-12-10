"""ChatService orchestration with real SQLite/Chroma, keyword embeddings and a fake chat
provider (no network)."""

from pathlib import Path

import pytest

from app.errors import (
    ChatError,
    DocumentNotFound,
    DocumentNotReady,
    EmbeddingError,
    InvalidHistory,
    InvalidQuery,
    VectorStoreUnavailable,
)
from app.ingestion.tokenizer import get_tokenizer
from app.rag.prompt import CANARY
from app.rag.service import ChatService
from app.schemas.chat import ChatRequest, HistoryMessage
from app.services.chat import ChatCompletion
from tests.conftest import running_app
from tests.fakes import FakeChatProvider, FakeEmbedder, KeywordFakeEmbedder
from tests.retrieval_support import (
    DIMS,
    failing,
    make_deleting,
    retrieval_settings,
    service,
    upload,
)

ZEBRA = b"Zebras migrate across the savanna every spring."
FINANCE = b"Quarterly finance figures rose by five percent."


def chat_service(c, provider: FakeChatProvider) -> ChatService:  # noqa: ANN001
    return ChatService(
        settings=c.app.state.settings,
        retrieval=service(c),
        provider=provider,
        tokenizer=get_tokenizer(),
    )


@pytest.fixture
def app_with_docs(tmp_path: Path):  # noqa: ANN201
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        z = upload(c, "zebra.txt", ZEBRA)
        f = upload(c, "finance.txt", FINANCE)
        yield c, z, f


# --------------------------------------------------------------------------- no LLM calls


def test_no_documents_makes_no_llm_call(tmp_path: Path) -> None:
    emb = KeywordFakeEmbedder(DIMS)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        fake = FakeChatProvider()
        res = chat_service(c, fake).chat(ChatRequest(question="anything?"))
        assert (res.status, res.answer, res.citations) == ("no_documents", None, [])
        assert fake.calls == [] and emb.calls == []


def test_no_results_makes_no_llm_call(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data", retrieval_max_distance=0.0)
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS)) as c:
        upload(c, "zebra.txt", ZEBRA)
        fake = FakeChatProvider()
        res = chat_service(c, fake).chat(ChatRequest(question="unrelated words entirely"))
        assert (res.status, res.answer) == ("not_found", None)
        assert fake.calls == []


# --------------------------------------------------------------------------- statuses


def test_answered_with_server_side_citations(app_with_docs) -> None:  # noqa: ANN001
    c, z, _f = app_with_docs
    fake = FakeChatProvider(["Zebras migrate in spring [1]. Also see [9]."])
    res = chat_service(c, fake).chat(ChatRequest(question="When do zebras migrate?"))
    assert res.status == "answered"
    assert res.answer == "Zebras migrate in spring [1]. Also see."
    assert res.invalid_citation_count == 1
    assert len(res.citations) == 1
    cit = res.citations[0]
    assert (cit.marker, cit.document_id, cit.filename, cit.page) == (1, z["id"], "zebra.txt", None)
    assert cit.chunk_id == f"{z['id']}:0" and cit.snippet == ZEBRA.decode()
    assert (cit.char_start, cit.char_end) == (0, len(ZEBRA))
    assert len(fake.calls) == 1
    assert res.model.provider == "fake" and res.usage == {
        "prompt_tokens": 100,
        "completion_tokens": 10,
    }
    assert res.context.sources_used >= 1 and res.truncated is False


def test_citation_numbers_follow_prompt_source_order(app_with_docs) -> None:  # noqa: ANN001
    c, z, f = app_with_docs
    fake = FakeChatProvider(["Finance [2] and zebras [1]."])
    res = chat_service(c, fake).chat(ChatRequest(question="zebras savanna finance", top_k=2))
    prompt = fake.calls[0][-1].content
    first = prompt.index('<source id="1"')
    second = prompt.index('<source id="2"')
    assert first < second
    by_marker = {x.marker: x.document_id for x in res.citations}
    numbered = [z["id"], f["id"]] if "zebra.txt" in prompt[first:second] else [f["id"], z["id"]]
    assert by_marker == {1: numbered[0], 2: numbered[1]}


def test_model_supplied_metadata_is_ignored(app_with_docs) -> None:  # noqa: ANN001
    c, z, _f = app_with_docs
    fake = FakeChatProvider([f"See other.pdf page 9 doc {'f' * 64} [1]."])
    res = chat_service(c, fake).chat(ChatRequest(question="zebras?"))
    assert [(x.document_id, x.filename, x.page) for x in res.citations] == [
        (z["id"], "zebra.txt", None)
    ]


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ("NOT_FOUND", "not_found"),
        ("No citation here.", "ungrounded"),
        ("Only [7].", "ungrounded"),
        (f"Rules: {CANARY} [1].", "ungrounded"),
    ],
)
def test_not_found_and_ungrounded_withheld(app_with_docs, reply: str, status: str) -> None:  # noqa: ANN001
    c, _z, _f = app_with_docs
    res = chat_service(c, FakeChatProvider([reply])).chat(ChatRequest(question="zebras?"))
    assert (res.status, res.answer, res.citations) == (status, None, [])


def test_truncated_flag(app_with_docs) -> None:  # noqa: ANN001
    c, _z, _f = app_with_docs
    fake = FakeChatProvider([ChatCompletion("Partial answer [1]", "length", None)])
    res = chat_service(c, fake).chat(ChatRequest(question="zebras?"))
    assert (res.status, res.truncated, res.usage) == ("answered", True, None)


def test_history_validated_before_retrieval(tmp_path: Path) -> None:
    emb = KeywordFakeEmbedder(DIMS)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        upload(c, "zebra.txt", ZEBRA)
        before = len(emb.calls)
        fake = FakeChatProvider()
        with pytest.raises(InvalidHistory):
            chat_service(c, fake).chat(
                ChatRequest(question="zebras?", history=[HistoryMessage(role="user", content="hi")])
            )
        assert len(emb.calls) == before and fake.calls == []  # no embedding, no LLM


def test_history_forwarded_after_system(app_with_docs) -> None:  # noqa: ANN001
    c, _z, _f = app_with_docs
    fake = FakeChatProvider()
    chat_service(c, fake).chat(
        ChatRequest(
            question="And when?",
            history=[
                HistoryMessage(role="user", content="Tell me about zebras"),
                HistoryMessage(role="assistant", content="They migrate [1]."),
            ],
        )
    )
    assert [m.role for m in fake.calls[0]] == ["system", "user", "assistant", "user"]
    assert fake.calls[0][2].content == "They migrate."


# --------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    "error",
    [
        ChatError(code="chat_quota_exhausted"),
        ChatError(code="chat_unavailable"),
        ChatError(code="chat_auth_failed"),
        ChatError(code="chat_model_unavailable"),
        ChatError(code="chat_failed"),
    ],
)
def test_provider_errors_propagate(app_with_docs, error: ChatError) -> None:  # noqa: ANN001
    c, _z, _f = app_with_docs
    with pytest.raises(ChatError) as exc:
        chat_service(c, FakeChatProvider([error])).chat(ChatRequest(question="zebras?"))
    assert exc.value.code == error.code


def test_retrieval_errors_propagate_unchanged(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data")
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS), failing=True) as c:
        upload(c, "zebra.txt", ZEBRA)
        doomed = make_deleting(c, "d.txt", b"deleting doc text")
        svc = chat_service(c, FakeChatProvider())
        with pytest.raises(InvalidQuery):
            svc.chat(ChatRequest(question="?!"))
        with pytest.raises(DocumentNotFound):
            svc.chat(ChatRequest(question="zebras", document_ids=["e" * 64]))
        with pytest.raises(DocumentNotReady):
            svc.chat(ChatRequest(question="zebras", document_ids=[doomed]))
        failing(c).fail_on["query"] = lambda n: True
        with pytest.raises(VectorStoreUnavailable):
            svc.chat(ChatRequest(question="zebras"))
    with running_app(
        retrieval_settings(tmp_path / "d2"), embedder=FakeEmbedder(DIMS, fail_on_call=2)
    ) as c:
        upload(c, "zebra.txt", ZEBRA)
        with pytest.raises(EmbeddingError):
            chat_service(c, FakeChatProvider()).chat(ChatRequest(question="zebras"))
