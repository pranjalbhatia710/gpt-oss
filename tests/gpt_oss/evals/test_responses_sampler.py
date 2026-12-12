from unittest.mock import patch

import pytest

pytest.importorskip("openai")
from openai.types.responses import Response

from gpt_oss.evals.responses_sampler import ResponsesSampler


@pytest.mark.parametrize(
    "reasoning_fields",
    [
        {},
        {"content": None},
        {"content": []},
        {"content": [{"type": "reasoning_text", "text": "Example."}]},
    ],
    ids=["omitted", "null", "empty", "present"],
)
def test_reasoning_item_does_not_retry_successful_response(reasoning_fields):
    response = Response.model_validate(
        {
            "id": "resp_test",
            "object": "response",
            "created_at": 1,
            "model": "test-model",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_test",
                    "summary": [],
                    **reasoning_fields,
                },
                {
                    "type": "message",
                    "id": "msg_test",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "B", "annotations": []}
                    ],
                },
            ],
        }
    )
    with patch("gpt_oss.evals.responses_sampler.OpenAI") as client:
        sampler = ResponsesSampler(model="test-model", reasoning_model=True)
    create = client.return_value.responses.create
    create.return_value = response
    prompt = [{"role": "user", "content": "Pick a letter."}]
    with patch(
        "gpt_oss.evals.responses_sampler.time.sleep",
        side_effect=AssertionError("unexpected retry"),
    ):
        result = sampler(prompt.copy())

    create.assert_called_once()
    assert result.response_text == "B"
    assert result.actual_queried_message_list == prompt
