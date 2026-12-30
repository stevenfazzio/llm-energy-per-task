# Where models' programs are run; see src/llm_energy_per_task/score_code.py.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
# The tests compare floating-point answers with numpy.
RUN pip install --no-cache-dir numpy==2.3.5
COPY judge.py /judge.py
ENTRYPOINT ["python", "-I", "/judge.py"]
