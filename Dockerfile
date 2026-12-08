FROM python:3.12-slim

WORKDIR /tcb

COPY . .

RUN pip install --no-cache-dir -c constraints.txt .

ENTRYPOINT ["tcb"]
