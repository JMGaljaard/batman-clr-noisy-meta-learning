FROM bitnami/python:3.10 as meta-learning
WORKDIR /differentiable-maml

COPY requirements-dev.txt requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip,mode=0777 pip install -r requirements.txt
