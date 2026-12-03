# Python 3.14: versão estável com instaladores prontos de todas as bibliotecas.
# (o app também roda local em 3.12 a 3.15)
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# 1) dependências primeiro: o Docker reaproveita essa camada se o requirements não mudar
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) código, modelo salvo e configuração do Streamlit
COPY .streamlit ./.streamlit
COPY app ./app

# roda sem privilégios de root
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /srv
USER appuser

EXPOSE 8501

# a imagem slim não tem curl; usamos o próprio Python
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health').status==200 else 1)"

CMD ["streamlit", "run", "app/app.py"]
