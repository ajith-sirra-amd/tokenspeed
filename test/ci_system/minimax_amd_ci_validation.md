# Review-fix validation on AMD

This fork-only branch combines the corrected #4304, #4305, #4306 and #4366
sources on upstream 61706c25d, including the resolved #4306 merge. It builds the current AMD Dockerfile, including
the source HIP memory-saver rebuild, then installs the pinned optional AITER
provider. Existing dependency/runtime images are not substituted.

TP4 runs the shared AMD unit task, the actual C8/C64 performance task, and
full GSM8K. TP8 runs full GSM8K. Both run the ROCm setup tests. Public CI YAML
files stay unchanged: saved copies adapt only the server checkpoint location
and served-model alias to the mounted checkpoint. The tokenizer preparation
in the performance command still uses its pinned Hub revision.

The setup tests include CPU checks of MI450 SDK discovery, not execution on
an MI450 simulator. Artifact results and cleanup must pass before continuing.

The refreshed source includes the explicit `routing_staged=False` test calls
required by the upstream MoE API. The previous TP4 run stopped at those
call-site errors before benchmark or GSM8K execution. All four current public
PR heads are recorded in `minimax_amd_pr_heads.json`.
