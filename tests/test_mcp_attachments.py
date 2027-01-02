"""An image or other file an MCP tool returned, on its way to the model: into the next model turn, the stored
conversation, a continued request and the chat message, and never into what the client gets."""

import base64

import pytest

from modelship.infer.base_infer import ContentSupport
from modelship.infer.infer_config import RawRequestProxy
from modelship.openai.mcp import result_budget
from modelship.openai.mcp.attachments import image_or_notice, with_attachments
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.outcomes import CallOutcome
from modelship.openai.protocol import ChatCompletionRequest, ResponsesRequest
from modelship.openai.protocol.responses.adapter import responses_request_to_chat
from modelship.openai.protocol.responses.call_notices import file_not_supported, tool_results_too_large
from modelship.openai.responses.errors import ResponsesApiError
from modelship.openai.responses.history import StoreHistory
from modelship.openai.responses.persistence import CompleteRecord, persist_response
from modelship.openai.responses.turn import ResponsesTurn
from modelship.openai.state import responses as responses_state
from tests.test_base_infer_prepare import _Infer
from tests.test_mcp_loop import FakeExecutor, FakeHandle, _answer_turn, _calls_turn, _output, _req, _run
from tests.test_responses_state import _fake_redis_store, _MemoryStore


@pytest.fixture(params=[_MemoryStore, _fake_redis_store], ids=["memory", "redis"])
def store(request):
    return request.param()


URL = "data:image/png;base64,iVBORw0KGgo="
IMAGE = {"type": "input_image", "image_url": URL}
CALL = {"type": "mcp_call", "id": "mcp_1", "name": "look", "server_label": "cam", "arguments": "{}", "error": None}
READ = [{"type": "input_text", "text": "camera 7"}, IMAGE]
SHOWN = [{"type": "text", "text": "camera 7"}, {"type": "image_url", "image_url": {"url": URL}}]


def _attachments(items) -> list:
    return [item.get("attachments") for item in items if item.get("type") == "mcp_call"]


async def _items(*items):
    for item in items:
        yield item


class TestAttachment:
    @pytest.mark.parametrize(
        ("head", "mime_type"),
        [
            (b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR", "image/png"),
            (b"\xff\xd8\xff\xe0\0\x10JFIF", "image/jpeg"),
            (b"GIF89a\0\1\0\1", "image/gif"),
            (b"GIF87a\0\1\0\1", "image/gif"),
            (b"RIFF\n\0\0\0WEBPVP8 ", "image/webp"),
            (b"RIFF\xff\xff\xff\xffWEBPVP8 ", "image/webp"),
        ],
    )
    @pytest.mark.parametrize("label", ["IMAGE/PNG", "application/octet-stream"])
    def test_an_image_is_known_by_its_content(self, head, mime_type, label):
        data = base64.b64encode(head).decode()
        assert image_or_notice(data, label) == {"type": "input_image", "image_url": f"data:{mime_type};base64,{data}"}

    @pytest.mark.parametrize(
        "head", [b"RIFF\n\0\0\0WAVEfmt ", b"BM\x46\0\0\0", b"%PDF-1.4\n%%EOF", b"<svg xmlns=", b""]
    )
    def test_any_other_file_is_a_notice(self, head):
        notice = {"type": "input_text", "text": file_not_supported("image/png")}
        assert image_or_notice(base64.b64encode(head).decode(), "image/png") == notice


class TestLoop:
    @pytest.mark.asyncio
    async def test_the_next_model_turn_reads_it_and_the_client_does_not(self):
        executor, context = FakeExecutor(), McpLoopContext()
        executor.calls.return_value = CallOutcome(output="camera 7", attachments=[IMAGE])
        handle = FakeHandle([_calls_turn("mcp_dice__roll"), _answer_turn("A garden.")])

        events = await _run(handle, _req(), executor=executor, context=context)

        request = handle.remote_calls[1][0][0]
        (read,) = [item for item in request.input if item.get("type") == "mcp_call"]
        assert (read["output"], read["attachments"]) == ("camera 7", [IMAGE])
        assert [item["output"] for item in _output(events) if item["type"] == "mcp_call"] == ["camera 7"]
        assert URL not in str(events)
        assert context.attachments == {read["id"]: [IMAGE]}

    @pytest.mark.asyncio
    async def test_the_calls_of_every_model_turn_share_one_limit(self, monkeypatch):
        monkeypatch.setattr(result_budget, "MAX_TURN_BYTES", 30)
        executor = FakeExecutor()
        executor.calls.return_value = CallOutcome(attachments=[IMAGE])
        turns = [_calls_turn("mcp_dice__roll"), _calls_turn("mcp_dice__roll", turn=1), _answer_turn("Two.")]
        handle = FakeHandle(turns)

        await _run(handle, _req(), executor=executor)

        request = handle.remote_calls[2][0][0]
        read = [item["attachments"] for item in request.input if item.get("type") == "mcp_call"]
        assert read == [[IMAGE], [{"type": "input_text", "text": tool_results_too_large(30)}]]


class TestStoredConversation:
    """A turn whose MCP call returned an image, run through ``ResponsesTurn`` and continued."""

    async def _run(self, store, response_id: str, parent=None) -> ResponsesTurn:
        request = ResponsesRequest(model="m", input="look", previous_response_id=parent)
        turn = await ResponsesTurn.prepare(request, StoreHistory(store, "u1"), set())
        call = {**CALL, "id": f"mcp_{response_id}", "output": "camera 7"}
        turn.context.attachments = {call["id"]: [IMAGE]}
        response = {"id": response_id, "status": "completed", "output": [call]}
        ended = {"type": "response.completed", "sequence_number": 1, "response": response}
        assert [item async for item in turn.persisted(_items(ended), store, "u1")] == [ended]
        return turn

    @pytest.mark.asyncio
    async def test_a_continued_request_reads_every_earlier_image(self, store):
        await self._run(store, "resp_1")
        await self._run(store, "resp_2", "resp_1")

        request = ResponsesRequest(model="m", input="what colour?", previous_response_id="resp_2")
        await ResponsesTurn.prepare(request, StoreHistory(store, "u1"), set())

        assert _attachments(request.input) == [[IMAGE], [IMAGE]]

    @pytest.mark.asyncio
    async def test_the_client_reads_back_only_the_text(self, store):
        await self._run(store, "resp_1")
        await self._run(store, "resp_2", "resp_1")

        record = await responses_state.read_async(store, "u1", "resp_2")
        assert record is not None
        items = await responses_state.input_items_async(store, "u1", record)

        assert record["response"]["output"][0]["output"] == "camera 7"
        assert URL not in str([record, items])

    @pytest.mark.asyncio
    async def test_a_background_run_stores_it_when_it_ends(self, store):
        queued = {"id": "resp_1", "status": "queued", "output": []}
        mcp = McpLoopContext().next_state()
        await responses_state.write_background(
            store, "u1", "resp_1", response=queued, parent=None, input_items=[], mcp=mcp
        )
        done = {"id": "resp_1", "status": "completed", "output": [{**CALL, "output": "camera 7"}]}
        ended = {"type": "response.completed", "sequence_number": 1, "response": done}
        context = McpLoopContext(attachments={"mcp_1": [IMAGE]})

        events = persist_response(_items(ended), store, identity="u1", write=CompleteRecord(), context=context)
        assert [event async for event in events] == [ended]

        history = await StoreHistory(store, "u1").parent("resp_1")
        assert _attachments(history.items) == [[IMAGE]]

    @pytest.mark.asyncio
    async def test_an_unstored_parents_images_are_stored_with_the_turn_that_continues_it(self, store):
        turn = await self._run(store, "resp_1")
        unstored = turn.as_parent({"id": "resp_1", "output": [{**CALL, "id": "mcp_resp_1", "output": "camera 7"}]})

        class Cached(StoreHistory):
            async def parent(self, response_id):
                return unstored

        request = ResponsesRequest(model="m", input="and now?", previous_response_id="resp_1")
        next_turn = await ResponsesTurn.prepare(request, Cached(store, "u1"), set())
        ended = {"type": "response.completed", "sequence_number": 1, "response": {"id": "resp_2", "output": []}}
        assert [item async for item in next_turn.persisted(_items(ended), store, "u1")]

        history = await StoreHistory(store, "u1").parent("resp_2")
        assert _attachments(history.items) == [[IMAGE]]
        record = await responses_state.read_async(store, "u1", "resp_2")
        assert record is not None
        assert URL not in str(await responses_state.input_items_async(store, "u1", record))

    @pytest.mark.asyncio
    async def test_a_client_cant_set_it(self, store):
        request = ResponsesRequest(model="m", input=[{**CALL, "output": "camera 7", "attachments": [IMAGE]}])
        with pytest.raises(ResponsesApiError) as refused:
            await ResponsesTurn.prepare(request, StoreHistory(store, "u1"), set())
        error = refused.value.err.error
        assert (error.code, error.param) == ("unknown_parameter", "input[0].attachments")


class _Vision(_Infer):
    def _content_support(self):
        return ContentSupport(image=True, audio=False)


def _tool_content(chat: object):
    assert isinstance(chat, ChatCompletionRequest)
    return chat.messages[-1]["content"]


class TestToolMessage:
    FUNCTION = (
        {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": READ},
    )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "items",
        [with_attachments([{**CALL, "output": "camera 7"}], {"mcp_1": [IMAGE]}), list(FUNCTION)],
        ids=["mcp call", "client function"],
    )
    async def test_a_vision_model_gets_it_and_another_a_notice(self, items):
        request = ResponsesRequest(model="m", input=items)

        vision = await _Vision()._prepare_responses(request, RawRequestProxy({}))
        text_only = await _Infer()._prepare_responses(request, RawRequestProxy({}))

        assert _tool_content(vision) == SHOWN
        assert _tool_content(text_only) == f"camera 7\n{file_not_supported('image')}"

    def test_a_file_is_a_notice(self):
        output = [{"type": "input_text", "text": "a"}, {"type": "input_file", "file_id": "f"}]
        request = ResponsesRequest(model="m", input=[self.FUNCTION[0], {**self.FUNCTION[1], "output": output}])

        assert _tool_content(responses_request_to_chat(request)) == "a" + file_not_supported("input_file")

    def test_a_part_of_an_unknown_kind_is_left_out(self):
        output = [{"type": "row", "id": 1}, {"type": "input_text", "text": "a"}, {"text": "b"}]
        request = ResponsesRequest(model="m", input=[self.FUNCTION[0], {**self.FUNCTION[1], "output": output}])

        assert _tool_content(responses_request_to_chat(request)) == "ab"
