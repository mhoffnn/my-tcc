import streamlit as st
import joblib
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

st.set_page_config(page_title="Detector de Autoria IA vs Humano", layout="wide")

st.title("Detector de Autoria: IA vs Humano")
st.markdown("""
Esta ferramenta se propõe a analisar textos dissertativos argumentativos e identificar se foram escritos por 
**humanos** ou **inteligências artificiais**.
""")

with st.sidebar:
    st.header("Sobre o Modelo:")
    st.markdown("""
    - **Acurácia**: 99.2%
    - **Técnica**: Machine Learning + Processamento de Linguagem Natural
    - **Treinado com**: 13,154 textos (6,577 humanos + 6,577 IA)
    - **Modelos de IA**: Deepseek, Gemini-2.5, GPT-4-mini, GPT-OSS, Grok-4, Llama-4-Maverick, Qwen-3.
    """)

    st.header("Como Usar:")
    st.markdown("""
    1. Cole seu texto na área abaixo
    2. Clique em **Analisar Texto**
    3. Veja o resultado e a análise detalhada
    """)


def preprocess_text(text):
    if isinstance(text, str) and text.strip():
        text = text.lower()

        ai_markers = [
            "inteligência artificial",
            "ia",
            "chatgpt",
            "gpt",
            "openai",
            "modelo de linguagem",
            "como um assistente",
            "como uma ia",
        ]

        for marker in ai_markers:
            text = text.replace(marker, "")

        text = re.sub(r"[^a-zA-Záéíóúâêîôûãõçàèìòùäëïöü\s]", "", text)

        tokens = word_tokenize(text, language="portuguese")
        stop_words = set(stopwords.words("portuguese"))

        tokens = [
            token for token in tokens if token not in stop_words and len(token) > 1
        ]
        return " ".join(tokens)
    return ""


@st.cache_resource
def load_model():
    try:
        model = joblib.load("/home/matheus/Tcc/output/model_logistic.pkl")
        return model
    except FileNotFoundError:
        st.error("Modelo não encontrado! Execute primeiro o script de treinamento.")
        return None


def analyze_text_features(text):
    ai_keywords = [
        "fundamental",
        "imperativo",
        "garantindo",
        "políticas",
        "promovendo",
        "crucial",
        "essencial",
        "paralelamente",
    ]

    found_keywords = []
    for keyword in ai_keywords:
        if keyword in text.lower():
            found_keywords.append(keyword)

    return found_keywords


st.header("Analisar Texto")

text_input = st.text_area(
    "Cole o texto dissertativo aqui:",
    height=200,
    placeholder="Digite ou cole o texto que deseja analisar...",
    help="Texto deve ter pelo menos 100 caracteres para análise",
)

if st.button("Analisar Texto", type="primary"):
    if not text_input or len(text_input.strip()) < 100:
        st.warning("Por favor, insira um texto com pelo menos 100 caracteres")
    else:
        model = load_model()

        if model is not None:
            with st.spinner("Analisando texto..."):
                processed_text = preprocess_text(text_input)

                if not processed_text:
                    st.error("Não foi possível processar o texto")
                    st.stop()

                probabilities = model.predict_proba([processed_text])[0]
                prediction = model.predict([processed_text])[0]
                confidence = max(probabilities)

                st.header("Resultado da Análise")

                col1, col2 = st.columns(2)

                with col1:
                    if prediction == 0:
                        st.success("## PROVAVELMENTE HUMANO")
                        st.metric(
                            label="Confiança",
                            value=f"{probabilities[0] * 100:.1f}%",
                            delta="Alta confiança"
                            if confidence > 0.9
                            else "Média confiança",
                        )
                    else:
                        st.error("## PROVAVELMENTE IA")
                        st.metric(
                            label="Confiança",
                            value=f"{probabilities[1] * 100:.1f}%",
                            delta="Alta confiança"
                            if confidence > 0.9
                            else "Média confiança",
                        )

                with col2:
                    prob_data = {
                        "Categoria": ["Humano", "Inteligência Artificial"],
                        "Probabilidade": [
                            probabilities[0] * 100,
                            probabilities[1] * 100,
                        ],
                    }

                st.header("Análise Detalhada")

                col3, col4, col5 = st.columns(3)

                with col3:
                    st.metric("Caracteres", len(text_input))

                with col4:
                    words = len(text_input.split())
                    st.metric("Palavras", words)

                with col5:
                    st.metric("Palavras Únicas", len(set(text_input.split())))

                found_keywords = analyze_text_features(text_input)

                if found_keywords:
                    st.warning(
                        f"Palavras características de IA encontradas: {', '.join(found_keywords)}"
                    )
                else:
                    st.info("Poucas palavras características de IA encontradas")

                st.info("""
                **Importante**: Esta é uma ferramenta educacional. 
                Resultados devem ser interpretados com cautela.
                """)

st.markdown("---")
st.markdown(
    "**TCC - Detecção de Autoria em Textos Dissertativos** | Desenvolvido com Streamlit"
)

