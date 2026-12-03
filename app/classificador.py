"""Lógica do classificador de SMS spam, separada da interface.

Aqui ficam: carregamento do pipeline salvo, validação da entrada e explicação
da predição. O pré-processamento NÃO é reimplementado: o pipeline salvo pela
equipe (TF-IDF + características numéricas + MultinomialNB) é usado como está.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

# O pipeline salvo referencia a função features.extrair_caracteristicas;
# o módulo precisa existir com esse nome para o joblib conseguir carregar.
import features  # noqa: F401

PASTA_MODELOS = Path(__file__).parent / "modelos"
CAMINHO_MODELO = PASTA_MODELOS / "melhor_modelo.joblib"
CAMINHO_METADADOS = PASTA_MODELOS / "metadados_modelo.json"
CAMINHO_RESUMO = PASTA_MODELOS / "resumo_avaliacao_final.json"

TAMANHO_MAXIMO = 1000  # a maior mensagem do dataset tem ~910 caracteres
TAMANHO_MINIMO = 2

# Ordem idêntica à de features.extrair_caracteristicas
NOMES_NUMERICOS = [
    "tamanho da mensagem",
    "número de palavras",
    "quantidade de dígitos",
    "quantidade de maiúsculas",
    "quantidade de '!'",
    "quantidade de '?'",
    "símbolos monetários ($ £ €)",
    "possui link",
    "proporção de maiúsculas",
]


class EntradaInvalida(ValueError):
    """Mensagem que não pode ser classificada (erro mostrado ao usuário)."""


@dataclass
class Resultado:
    rotulo: str  # "spam" ou "ham"
    prob_spam: float
    prob_ham: float
    avisos: list[str] = field(default_factory=list)
    indicios_spam: list[tuple[str, float]] = field(default_factory=list)
    indicios_ham: list[tuple[str, float]] = field(default_factory=list)


def carregar_modelo():
    """Carrega o pipeline completo (pré-processamento + classificador)."""
    if not CAMINHO_MODELO.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {CAMINHO_MODELO}. "
            "Copie melhor_modelo.joblib para app/modelos/."
        )
    return joblib.load(CAMINHO_MODELO)


def carregar_json(caminho: Path) -> dict:
    if not caminho.exists():
        return {}
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def validar_mensagem(texto: str | None) -> str:
    """Valida e normaliza a entrada. Levanta EntradaInvalida com mensagem clara."""
    if texto is None or not texto.strip():
        raise EntradaInvalida("Digite uma mensagem antes de classificar.")

    # remove caracteres de controle (exceto quebra de linha e tab) e espaços nas pontas
    texto = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", texto).strip()

    if len(texto) < TAMANHO_MINIMO:
        raise EntradaInvalida(
            f"A mensagem é muito curta (mínimo de {TAMANHO_MINIMO} caracteres)."
        )
    if len(texto) > TAMANHO_MAXIMO:
        raise EntradaInvalida(
            f"A mensagem tem {len(texto)} caracteres; o máximo aceito é "
            f"{TAMANHO_MAXIMO}. SMS normalmente têm até 160."
        )
    if not re.search(r"[A-Za-z]", texto):
        raise EntradaInvalida(
            "A mensagem precisa conter palavras em inglês (letras A-Z). "
            "Só números ou símbolos não podem ser analisados."
        )
    return texto


def _avisos(texto: str, modelo) -> list[str]:
    avisos = []
    letras = re.findall(r"[^\W\d_]", texto)
    if letras:
        nao_ascii = sum(1 for c in letras if ord(c) > 127)
        if nao_ascii / len(letras) > 0.3:
            avisos.append(
                "Parte grande do texto não parece inglês. O modelo foi treinado "
                "só com SMS em inglês, então o resultado pode ser pouco confiável."
            )

    vocabulario = modelo.named_steps["features"].transformer_list[0][1].vocabulary_
    palavras = re.findall(r"(?u)\b\w\w+\b", texto.lower())
    if palavras and not any(p in vocabulario for p in palavras):
        avisos.append(
            "Nenhuma palavra da mensagem aparece no vocabulário de treino. "
            "O resultado reflete apenas as características numéricas (tamanho, "
            "dígitos, símbolos) e deve ser visto com cautela."
        )
    elif len(palavras) < 3:
        avisos.append(
            "Mensagem com poucas palavras: o resultado tende a ser menos confiável."
        )
    return avisos


def _explicar(modelo, texto: str, top: int = 5):
    """Contribuição de cada atributo para 'spam' vs 'ham' no Naive Bayes.

    Para MultinomialNB, o log-odds é a soma, sobre os atributos, de
    valor_do_atributo * (log P(atributo|spam) - log P(atributo|ham)),
    mais o termo da probabilidade a priori. Positivo empurra para spam.
    """
    uniao = modelo.named_steps["features"]
    clf = modelo.named_steps["classifier"]
    if not hasattr(clf, "feature_log_prob_"):
        return [], []

    classes = list(clf.classes_)
    i_spam, i_ham = classes.index("spam"), classes.index("ham")
    x = uniao.transform([texto])
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    peso = clf.feature_log_prob_[i_spam] - clf.feature_log_prob_[i_ham]
    contrib = x * peso

    tfidf = uniao.transformer_list[0][1]
    nomes = [f"“{p}”" for p in tfidf.get_feature_names_out()] + NOMES_NUMERICOS
    if len(nomes) != len(contrib):
        return [], []

    ordem = np.argsort(contrib)
    spam = [(nomes[i], float(contrib[i])) for i in ordem[::-1][:top] if contrib[i] > 0]
    ham = [(nomes[i], float(contrib[i])) for i in ordem[:top] if contrib[i] < 0]
    return spam, ham


def classificar(texto: str | None, modelo) -> Resultado:
    """Valida, classifica e explica. Usa predict_proba do pipeline salvo."""
    texto = validar_mensagem(texto)
    classes = list(modelo.classes_)
    probs = modelo.predict_proba([texto])[0]
    p_spam = float(probs[classes.index("spam")])
    p_ham = float(probs[classes.index("ham")])
    indicios_spam, indicios_ham = _explicar(modelo, texto)
    return Resultado(
        rotulo="spam" if p_spam >= p_ham else "ham",
        prob_spam=p_spam,
        prob_ham=p_ham,
        avisos=_avisos(texto, modelo),
        indicios_spam=indicios_spam,
        indicios_ham=indicios_ham,
    )
