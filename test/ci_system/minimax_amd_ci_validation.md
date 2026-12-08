# Fork qualification on AMD hosts

This validation branch runs the public MiniMax CI YAML through `pipeline.py`.
It supports the supplied MI350X and MI355X runner mounts. The model directory
is mounted read-only at its original path so checkpoint symlinks remain valid.

When `model_path` is supplied, a saved copy of the YAML changes only the server
model argument to that directory and removes the Hub revision argument.
The served model alias stays `MiniMaxAI/MiniMax-M3.1-Flash`, preserving
the name used by the unchanged EvalScope client.
Execution settings, full GSM8K evaluation and the 95% gate stay unchanged.
The checkpoint report records shard verification and config SHA256; the
local directory alone does not establish its Hub revision. The source YAML
and the public PR branches are unchanged.

Use the `accuracy` workflow phase with TP4 and TP8. The TP4 run also executes
the shared unit-test YAML. The standard AMD Dockerfile builds the runtime,
including the shared HIP/HSA setup; the experimental performance stack is
qualified separately.
