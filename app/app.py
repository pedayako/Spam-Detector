"""Detector de SMS spam — interface web (Streamlit).

Executar:  streamlit run app/app.py
"""
import streamlit as st

from classificador import (
    CAMINHO_METADADOS,
    CAMINHO_RESUMO,
    TAMANHO_MAXIMO,
    EntradaInvalida,
    carregar_json,
    carregar_modelo,
    classificar,
)

st.set_page_config(
    page_title="Detector de SMS Spam",
    page_icon="📱",
    layout="centered",
)

EXEMPLOS = {
    "🚨 Spam clássico": "WIN a FREE mobile phone! Text WIN to 80086 now to claim your prize!",
    "🎁 Spam com link": "URGENT! You have won a £1000 cash prize. Visit www.claim-prize.com or call 09061701461 now!",
    "💬 Mensagem normal": "Hey, are we still meeting for lunch tomorrow? Let me know what time works.",
    "🤔 Caso difícil (free)": "I have free time",
}


@st.cache_resource(show_spinner="Carregando modelo...")
def obter_modelo():
    return carregar_modelo()


def usar_exemplo(texto: str):
    st.session_state["mensagem"] = texto


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("ℹ️ Sobre a ferramenta")
    st.markdown(
        "**Para quem é:** qualquer pessoa que queira checar se um SMS em "
        "**inglês** parece spam, e estudantes que queiram ver como um "
        "classificador de texto decide.\n\n"
        "**O que faz:** estima a probabilidade de a mensagem ser spam usando "
        "um modelo de aprendizado de máquina (TF-IDF + Naive Bayes) treinado "
        "no SMS Spam Collection."
    )

    st.header("⚠️ Limitações")
    st.markdown(
        "- Só funciona bem com **inglês**; o treino usou SMS britânicos e "
        "de Singapura coletados há mais de uma década.\n"
        "- **Não é um filtro de segurança.** Golpes novos ou bem escritos "
        "podem passar, e mensagens legítimas podem ser marcadas como spam.\n"
        "- Palavras isoladas como *free* pesam muito; frases curtas e "
        "ambíguas são menos confiáveis.\n"
        "- A decisão é apenas estatística: não verifica remetente, links "
        "nem o conteúdo de sites.\n"
        "- Não substitui o seu julgamento. Na dúvida, não clique em links "
        "nem envie dados pessoais."
    )

    st.header("🔒 Privacidade")
    st.markdown("As mensagens são processadas em memória e **não são armazenadas**.")

    resumo = carregar_json(CAMINHO_RESUMO)
    meta = carregar_json(CAMINHO_METADADOS)
    if resumo:
        m = resumo.get("metricas_teste", {})
        with st.expander("📊 Desempenho do modelo (conjunto de teste)"):
            st.markdown(f"**Modelo:** {resumo.get('modelo_selecionado', '—')}")
            st.markdown(
                f"- F1-score: **{m.get('F1-score', 0):.3f}**\n"
                f"- Precisão: {m.get('Precision', 0):.3f}\n"
                f"- Revocação: {m.get('Recall', 0):.3f}\n"
                f"- Acurácia: {m.get('Accuracy', 0):.3f}\n"
                f"- AUC-ROC: {m.get('AUC-ROC', 0):.3f}\n"
                f"- Mensagens de teste: {resumo.get('quantidade_teste', '—')}"
            )
            if meta:
                st.caption(f"scikit-learn {meta.get('sklearn_version', '?')} · seed {meta.get('random_state', '?')}")

# ---------------------------------------------------------------- página principal
st.title("📱 Detector de SMS Spam")
st.write(
    "Cole uma mensagem em **inglês** e veja se o modelo a considera **spam** "
    "(indesejada/golpe) ou **ham** (legítima)."
)

st.caption("Exemplos para testar:")
colunas = st.columns(len(EXEMPLOS))
for coluna, (rotulo, texto) in zip(colunas, EXEMPLOS.items()):
    coluna.button(
        rotulo,
        on_click=usar_exemplo,
        args=(texto,),
        width="stretch",
    )

mensagem = st.text_area(
    "Mensagem",
    key="mensagem",
    height=140,
    placeholder="Ex.: Congratulations! You won a free ticket. Reply YES to claim.",
    help=f"Até {TAMANHO_MAXIMO} caracteres. SMS normalmente têm até 160.",
)
st.caption(f"{len(mensagem or '')} / {TAMANHO_MAXIMO} caracteres")

if st.button("Classificar mensagem", type="primary"):
    try:
        modelo = obter_modelo()
    except FileNotFoundError as erro:
        st.error(str(erro))
        st.stop()

    try:
        r = classificar(mensagem, modelo)
    except EntradaInvalida as erro:
        st.error(f"⚠️ {erro}")
    else:
        st.divider()
        if r.rotulo == "spam":
            st.error(f"🚨 **SPAM** — probabilidade de {r.prob_spam:.1%}")
        else:
            st.success(f"✅ **NÃO É SPAM (ham)** — probabilidade de {r.prob_ham:.1%}")

        c1, c2 = st.columns(2)
        c1.metric("Probabilidade de spam", f"{r.prob_spam:.1%}")
        c2.metric("Probabilidade de ham", f"{r.prob_ham:.1%}")
        st.progress(min(max(r.prob_spam, 0.0), 1.0), text="Probabilidade de spam")

        if 0.3 <= r.prob_spam <= 0.7:
            st.warning(
                "A probabilidade está numa zona intermediária: o modelo está "
                "**incerto** sobre esta mensagem. Use com cautela."
            )
        for aviso in r.avisos:
            st.warning(aviso)

        if r.indicios_spam or r.indicios_ham:
            st.subheader("Por que esse resultado?")
            st.caption(
                "Atributos que mais influenciaram a decisão do modelo nesta "
                "mensagem. Aspas indicam palavras ou pares de palavras."
            )
            esquerda, direita = st.columns(2)
            with esquerda:
                st.markdown("**Empurram para spam 🚨**")
                if r.indicios_spam:
                    for nome, valor in r.indicios_spam:
                        st.markdown(f"- {nome} (+{valor:.2f})")
                else:
                    st.markdown("_nenhum atributo relevante_")
            with direita:
                st.markdown("**Empurram para ham ✅**")
                if r.indicios_ham:
                    for nome, valor in r.indicios_ham:
                        st.markdown(f"- {nome} ({valor:.2f})")
                else:
                    st.markdown("_nenhum atributo relevante_")
            st.caption(
                "Os valores são contribuições para o log da razão de "
                "probabilidades (spam vs. ham); a frequência geral de cada "
                "classe no treino também entra no cálculo."
            )

st.divider()
st.caption(
    "Trabalho final de Inteligência Artificial (DEIN0118) · UFMA. "
    "Ferramenta educacional: não use como única barreira contra fraudes."
)
