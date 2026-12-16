FROM python:3.13.9-slim
WORKDIR study
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY code code
RUN python -m pip install --no-deps . && python -m pytest -q
ENTRYPOINT ["python", "-m", "ted_bsv"]
CMD ["capacity"]
