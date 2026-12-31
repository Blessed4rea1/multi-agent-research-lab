FROM python:3.15-slim
RUN useradd --create-home --uid 10001 lab
WORKDIR /lab
COPY pyproject.toml README.md ./
COPY research_lab ./research_lab
RUN pip install --no-cache-dir .
USER lab
ENTRYPOINT ["python", "-m", "research_lab"]
