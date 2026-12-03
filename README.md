# 📱 Detector de SMS Spam

Aplicação web que recebe uma mensagem **em inglês** e informa se ela é **spam** ou **ham** (legítima), com a probabilidade da previsão e os atributos que mais influenciaram a decisão.

Trabalho final de Inteligência Artificial (DEIN0118, UFMA, 2026.2) — Parte 2: a aplicação.

- **Modelo:** TF-IDF (palavras e bigramas) + 9 características numéricas + Multinomial Naive Bayes, treinado no [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- **Interface:** Streamlit.
- **Vídeo de demonstração:** [assistir no Google Drive](https://drive.google.com/file/d/180GMkXntJiGUN5lroIot_hP-IkRD7GvE/view?usp=sharing)
- **Artigo:** [docs/artigo.pdf](docs/artigo.pdf)

---

## Como executar (recomendado: Docker)

Só é necessário ter o [Docker](https://docs.docker.com/get-docker/) instalado. Nenhuma outra configuração.

```bash
git clone <URL-DO-REPOSITORIO>
cd spam-detector

docker compose up --build
```

Quando terminar de construir, abra **http://localhost:8501** no navegador.

Para parar: `Ctrl+C` (ou `docker compose down`).

Alternativa sem o Compose:

```bash
docker build -t detector-spam-sms .
docker run --rm -p 8501:8501 detector-spam-sms
```

> Se a porta 8501 já estiver em uso, troque o primeiro número, por exemplo `-p 8080:8501`, e abra http://localhost:8080.

## Executar sem Docker

Requer **Python 3.12 a 3.15**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

As versões em `requirements.txt` são **exatamente as usadas para exportar o modelo** (scikit-learn 1.9.1, numpy 2.5.5, joblib 1.6.0; veja `app/modelos/metadados_modelo.json`). Isso é necessário porque um arquivo `.joblib` só carrega na mesma versão do scikit-learn em que foi salvo.

## Testes automatizados

```bash
pip install -r requirements-dev.txt
pytest -q
```

Cobrem a classificação (spam/ham), as probabilidades, a explicação, a validação de entradas inválidas e a interface Streamlit.

---

## Estrutura

```
spam-detector/
├── app/
│   ├── app.py              # interface Streamlit
│   ├── classificador.py    # carrega o pipeline, valida a entrada, classifica e explica
│   ├── features.py         # função de características numéricas usada no treino
│   └── modelos/
│       ├── melhor_modelo.joblib        # pipeline completo salvo no treinamento
│       ├── metadados_modelo.json
│       └── resumo_avaliacao_final.json # métricas exibidas na barra lateral
├── src/
│   └── reexportar_modelo.py  # refaz o treino da configuração final e salva o .joblib
├── docs/
│   └── artigo.pdf          # artigo do trabalho
├── dados/                  # dataset_treinamento.csv e dataset_teste.csv (mesma divisão do experimento)
├── tests/                  # testes automatizados (pytest)
├── .streamlit/config.toml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

## Como a aplicação usa o modelo

O arquivo `melhor_modelo.joblib` é um `Pipeline` do scikit-learn que já contém **todo** o pré-processamento (TF-IDF, extração e normalização das características numéricas) e o classificador. A aplicação chama `predict_proba` direto nele, **sem reimplementar nenhum pré-processamento**, garantindo o mesmo tratamento do treino.

O pipeline referencia a função `extrair_caracteristicas` do módulo `features`. Por isso `app/features.py` precisa continuar com esse nome e esse conteúdo.

### Atualizar as bibliotecas (ou erro ao carregar o modelo)

Se aparecer erro como `'MaxAbsScaler' object has no attribute 'clip'` ou `InconsistentVersionWarning`, o `.joblib` foi salvo numa versão diferente do scikit-learn da sua máquina. Resolva re-exportando o modelo com as bibliotecas instaladas:

```bash
python src/reexportar_modelo.py
```

O script treina de novo **a mesma configuração final** (TF-IDF + características numéricas + Multinomial Naive Bayes com `alpha=0.01`) nos mesmos dados de treino, confere que as métricas no teste são idênticas às do experimento original (F1 = 0,9565) e só então sobrescreve `app/modelos/melhor_modelo.joblib`. Ele **não refaz** a seleção de modelos nem a busca de hiperparâmetros.

Nesta versão do projeto o modelo foi re-exportado de scikit-learn 1.6.1 para 1.9.1, e as probabilidades nas 1032 mensagens de teste ficaram idênticas às do modelo original.

### Trocar o modelo por outro

1. Substitua `app/modelos/melhor_modelo.joblib` (e, se quiser, os dois `.json`).
2. Se as versões de scikit-learn/numpy/joblib do novo treino mudarem, atualize o `requirements.txt` (veja `metadados_modelo.json`).
3. Se mudar o `features.py`, copie a nova versão para `app/`.
4. Rode `pytest -q` e reconstrua a imagem (`docker compose up --build`).

## Validação de entradas

| Entrada | Resposta |
|---|---|
| vazia ou só espaços | erro: "Digite uma mensagem…" |
| menos de 2 caracteres | erro: mensagem muito curta |
| mais de 1000 caracteres | erro com o tamanho informado |
| sem nenhuma letra (só números/símbolos) | erro: precisa conter palavras em inglês |
| texto que não parece inglês | aviso (a classificação continua) |
| nenhuma palavra no vocabulário de treino | aviso de resultado pouco confiável |
| probabilidade entre 30% e 70% | aviso de incerteza |

## Limitações

- Funciona apenas com **inglês**; o dataset tem SMS antigos (Reino Unido e Singapura).
- Não é um filtro de segurança: golpes novos ou bem escritos podem passar e mensagens legítimas podem ser marcadas como spam.
- A decisão é estatística; não verifica remetente, links ou sites.
- Mensagens curtas e ambíguas (por exemplo, com a palavra *free*) são menos confiáveis.

## Privacidade

As mensagens são processadas em memória e **não são salvas nem registradas** pela aplicação.

## Publicar online (opcional, vale bônus)

**Streamlit Community Cloud** (grátis): suba o repositório no GitHub público, acesse https://share.streamlit.io, escolha o repositório e use `app/app.py` como arquivo principal. O `requirements.txt` da raiz é usado automaticamente. Em *Advanced settings*, escolha Python 3.12 ou mais novo.

## Dados

SMS Spam Collection v.1 (Almeida, Gómez Hidalgo & Yamakami, 2011), 5.574 mensagens em inglês, disponível no UCI Machine Learning Repository. Confirme a licença na página do dataset e cite a fonte no artigo.
