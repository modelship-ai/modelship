"""End-to-end coverage for `llama_server_config.spec` on CPU: MTP layers in the model's own GGUF, and a separate
drafter passed as `draft_model`."""

import os

import pytest

from tests.conftest import MODEL_CONFIGS
from tests.test_llama_server_integration import _llama_server


@pytest.fixture(scope="module", params=["mtp-in-model-llama-server", "mtp-drafter-llama-server"])
def model(request, model_deployer) -> str:
    model_deployer.deploy(request.param)
    return request.param


@pytest.mark.integration
@pytest.mark.llama_server
class TestMtpLlamaServer:
    def test_it_answers(self, client, model):
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "List the numbers from 1 to 30, comma separated."}],
            temperature=0,
            max_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        assert "1, 2, 3" in (completion.choices[0].message.content or "")

    def test_llama_server_gets_the_spec_flags_with_local_paths(self, model):
        cmdline = _llama_server(model).cmdline()
        assert cmdline[cmdline.index("--spec-type") + 1] == "draft-mtp"
        assert cmdline[cmdline.index("--spec-draft-n-max") + 1] == "2"

        if "draft_model" not in MODEL_CONFIGS[model]["llama_server_config"]["spec"]:
            assert "-md" not in cmdline
            return
        drafter = cmdline[cmdline.index("-md") + 1]
        assert os.path.isabs(drafter) and os.path.isfile(drafter)
