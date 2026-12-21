FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY cpp ./cpp
COPY configs ./configs
COPY tests ./tests
COPY main.py Readme.md ./

RUN pip install --no-cache-dir -e ".[dev]" pybind11 && \
    cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build cpp/build -j2

CMD ["sh", "-c", "ctest --test-dir cpp/build --output-on-failure && pytest -v"]
