import re
import numpy as np

def extrair_caracteristicas(textos):

    caracteristicas = []

    for texto in textos:

        comprimento = len(texto)

        num_palavras = len(texto.split())

        num_digitos = len(
            re.findall(r"\d", texto)
        )

        num_maiusculas = len(
            re.findall(r"[A-Z]", texto)
        )

        num_exclamacoes = texto.count("!")

        num_interrogacoes = texto.count("?")

        num_simbolos_monetarios = len(
            re.findall(r"[$£€]", texto)
        )

        possui_link = int(
            bool(re.search(
                r"https?://|www\.",
                texto,
                re.IGNORECASE
            ))
        )

        proporcao_maiusculas = (
            num_maiusculas / max(comprimento, 1)
        )

        caracteristicas.append([
            comprimento,
            num_palavras,
            num_digitos,
            num_maiusculas,
            num_exclamacoes,
            num_interrogacoes,
            num_simbolos_monetarios,
            possui_link,
            proporcao_maiusculas
        ])

    return np.array(
        caracteristicas,
        dtype=float
    )
