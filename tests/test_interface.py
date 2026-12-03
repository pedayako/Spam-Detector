"""Teste da interface Streamlit sem abrir navegador (streamlit.testing)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_mensagem_vazia_mostra_erro():
    at = _app()
    at.button[-1].click().run()
    assert at.error and "Digite uma mensagem" in at.error[0].value


def test_spam_mostra_resultado_e_probabilidade():
    at = _app()
    at.text_area(key="mensagem").set_value(
        "WIN a FREE mobile phone! Text WIN now!"
    ).run()
    at.button[-1].click().run()
    assert not at.exception
    assert any("SPAM" in e.value for e in at.error)
    assert at.metric


def test_ham_mostra_sucesso():
    at = _app()
    at.text_area(key="mensagem").set_value("Ok lar... Joking wif u oni...").run()
    at.button[-1].click().run()
    assert any("HAM" in s.value.upper() for s in at.success)
