ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# Fork qualification only. Public CI uses the YAML install stages directly.
RUN AITER_USE_SYSTEM_TRITON=1 python3 -m pip install --no-build-isolation \
        -r tokenspeed-kernel/python/requirements/rocm-aiter.txt && \
    python3 -m uv venv --seed --clear /tmp/evalscope-perf && \
    python3 -m uv pip install --python /tmp/evalscope-perf/bin/python \
        'evalscope[perf]==1.11.1'
