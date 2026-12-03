"""Testes automatizados do pipeline e da validação de entrada.

Executar:  pytest -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from classificador import (  # noqa: E402
    TAMANHO_MAXIMO,
    EntradaInvalida,
    carregar_modelo,
    classificar,
    validar_mensagem,
)


@pytest.fixture(scope="module")
def modelo():
    return carregar_modelo()


SPAMS = [
    "WIN a FREE mobile phone! Text WIN now!",
    "URGENT! You have won a £1000 cash prize. Call 09061701461 now!",
    "Claim your free prize now! Visit www.prize-claim.com",
]
HAMS = [
    "Ok lar... Joking wif u oni...",
    "Hey, are we still meeting for lunch tomorrow?",
    "I have free time",
    "Are you free today?",
]


@pytest.mark.parametrize("texto", SPAMS)
def test_detecta_spam(modelo, texto):
    r = classificar(texto, modelo)
    assert r.rotulo == "spam"
    assert r.prob_spam > 0.5


@pytest.mark.parametrize("texto", HAMS)
def test_detecta_ham(modelo, texto):
    r = classificar(texto, modelo)
    assert r.rotulo == "ham"
    assert r.prob_ham > 0.5


def test_probabilidades_somam_um(modelo):
    r = classificar("Congratulations, you won!", modelo)
    assert r.prob_spam + r.prob_ham == pytest.approx(1.0)
    assert 0.0 <= r.prob_spam <= 1.0


def test_explicacao_tem_indicios_para_spam(modelo):
    r = classificar(SPAMS[1], modelo)
    assert r.indicios_spam, "deveria listar atributos que empurram para spam"


@pytest.mark.parametrize(
    "entrada",
    [None, "", "   ", "\n\t", "a", "12345 !!! ???", "x" * (TAMANHO_MAXIMO + 1)],
)
def test_entradas_invalidas(entrada):
    with pytest.raises(EntradaInvalida):
        validar_mensagem(entrada)


def test_aviso_para_texto_fora_do_vocabulario(modelo):
    r = classificar("zzzzqqq xxxyyy", modelo)
    assert r.avisos


def test_remove_caracteres_de_controle():
    assert validar_mensagem("hello\x00 world") == "hello world"
