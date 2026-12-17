from modelship.openai.utils.call_marker import CallMarker, call_marker, turn_text


class TestTurnText:
    def test_the_turn_starts_where_the_renderings_part(self):
        assert turn_text("<s>user hi</s><s>assistant ok", "<s>user hi</s><s>assistant [CALL]f") == "[CALL]f"

    def test_a_cut_inside_a_tag_moves_back_to_its_start(self):
        assert turn_text("a <text>ok</text>", "a <tool_call>f") == "<tool_call>f"


class TestCallMarker:
    def test_the_marker_is_a_preserved_token_before_the_name(self):
        assert call_marker([(9, "[TOOL_CALLS]")], {9}) == CallMarker(9, "[TOOL_CALLS]")

    def test_an_empty_reasoning_block_before_the_call_is_passed(self):
        tokens = [(1, "<think>"), (5, "\n\n"), (2, "</think>"), (5, "\n\n"), (3, "<tool_call>"), (6, "\n")]

        assert call_marker(tokens, {1, 2, 3}) == CallMarker(3, "<tool_call>")

    def test_a_call_without_a_preserved_token_has_none(self):
        assert call_marker([(10, '{"'), (11, "name")], {1, 2}) is None

    def test_a_closing_tag_alone_is_no_marker(self):
        assert call_marker([(2, "</think>")], {2}) is None
