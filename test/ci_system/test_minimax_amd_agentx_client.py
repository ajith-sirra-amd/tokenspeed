# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""CPU preflight of real AgentX workers before dataset notification arrives."""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("aiperf")

from aiperf.common.enums import CreditPhase
from aiperf.common.models import Conversation, Text, Turn
from aiperf.config import BenchmarkConfig, BenchmarkRun
from aiperf.credit.structs import Credit, CreditContext
from aiperf.workers.worker import Worker


def make_worker(artifact_dir: Path) -> Worker:
    cfg = BenchmarkConfig.model_validate(
        {
            "models": ["test-model"],
            "endpoint": {
                "type": "chat",
                "urls": ["http://127.0.0.1:1/v1"],
                "streaming": True,
            },
            "datasets": [{"name": "default", "type": "synthetic"}],
            "phases": [
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "concurrency": 1,
                    "requests": 1,
                }
            ],
        }
    )
    return Worker(
        run=BenchmarkRun(
            benchmark_id="cache-preflight",
            cfg=cfg,
            artifact_dir=artifact_dir,
            random_seed=42,
            variables={},
        ),
        service_id="cache-preflight-worker",
    )


def test_session_borrow_before_dataset_notification(tmp_path, monkeypatch):
    async def check():
        worker = make_worker(tmp_path)
        original = Conversation(
            session_id="trace",
            turns=[Turn(role="user", texts=[Text(contents=["hello"])])],
        )

        # No DatasetManager is running in this CPU check. Replace only its
        # network request; construction, cache lookup and cloning stay real.
        async def dataset_response(conversation_id, credit_context):
            return original

        monkeypatch.setattr(
            worker, "_request_conversation_from_dataset_manager", dataset_response
        )
        context = CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.WARMUP,
                conversation_id="trace",
                x_correlation_id="session",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
            ),
            drop_perf_ns=0,
        )
        first = await worker._borrow_conversation_for_session(credit_context=context)
        second = await worker._borrow_conversation_for_session(credit_context=context)
        first.turns[0].texts[0].contents[0] = "session-only marker"
        first.turns.append(Turn(role="assistant"))
        assert len(second.turns) == len(original.turns) == 1
        assert second.turns[0].texts[0].contents == ["hello"]
        assert original.turns[0].texts[0].contents == ["hello"]

    asyncio.run(check())
