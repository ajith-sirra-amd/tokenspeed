ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# Fork qualification only. Public CI installs EvalScope through its YAML.
RUN python3 -m uv venv --seed --clear /tmp/evalscope-perf && \
    python3 -m uv pip install --python /tmp/evalscope-perf/bin/python \
        'evalscope[perf]==1.11.1'
