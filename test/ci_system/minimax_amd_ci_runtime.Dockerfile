ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# Preserve the qualified kernel/dependency stack while updating runtime code.
COPY python /workspace/python
COPY test/runtime /workspace/test/runtime
RUN python3 -m pip install --no-deps /workspace/python --no-build-isolation
