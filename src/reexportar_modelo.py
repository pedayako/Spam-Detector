"""Re-exporta o modelo final nas versões atuais das bibliotecas.

Por quê: arquivos .joblib só carregam com a mesma versão do scikit-learn em que
foram salvos. Para atualizar as bibliotecas sem mudar o resultado, este script
refaz o treino com EXATAMENTE a configuração escolhida no experimento original
(Multinomial Naive Bayes + Numéricas):

  - TF-IDF com ngram_range=(1, 2)
  - 9 características numéricas (app/features.py) + MaxAbsScaler
  - MultinomialNB(alpha=0.01)
  - mesmos conjuntos de treino e teste (dados/dataset_treinamento.csv e dataset_teste.csv)

Nenhuma decisão do experimento é refeita (sem nova busca de hiperparâmetros) e
o conjunto de teste é usado apenas para CONFERIR que as métricas continuam as mesmas.

Executar na raiz do projeto:   python src/reexportar_modelo.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
import features  # noqa: E402  (mesma função usada no treino original)

SEED = 42
PASTA_MODELOS = RAIZ / "app" / "modelos"


def criar_pipeline() -> Pipeline:
    numericas = Pipeline(
        [
            ("extracao", FunctionTransformer(features.extrair_caracteristicas, validate=False)),
            ("normalizacao", MaxAbsScaler()),
        ]
    )
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("textuais", TfidfVectorizer(ngram_range=(1, 2))),
                        ("numericas", numericas),
                    ]
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.01)),
        ]
    )


def main() -> None:
    treino = pd.read_csv(RAIZ / "dados" / "dataset_treinamento.csv")
    teste = pd.read_csv(RAIZ / "dados" / "dataset_teste.csv")
    X_tr, y_tr = treino["text"].astype(str), treino["label"]
    X_te, y_te = teste["text"].astype(str), teste["label"]
    print(f"treino: {len(treino)} | teste: {len(teste)}")

    modelo = criar_pipeline().fit(X_tr, y_tr)  # tudo ajustado só no treino

    p = modelo.predict_proba(X_te)[:, list(modelo.classes_).index("spam")]
    pred = np.where(p >= 0.5, "spam", "ham")
    y_bin = (y_te == "spam").astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=["ham", "spam"]).ravel()
    metricas = {
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred, pos_label="spam"),
        "Recall": recall_score(y_te, pred, pos_label="spam"),
        "F1-score": f1_score(y_te, pred, pos_label="spam"),
        "AUC-ROC": roc_auc_score(y_bin, p),
        "Average Precision": average_precision_score(y_bin, p),
    }
    for k, v in metricas.items():
        print(f"  {k:18s} {v:.4f}")
    print(f"  matriz de confusão: VN={tn} FP={fp} FN={fn} VP={tp}")

    # --- confere contra o resumo do experimento original --------------------
    original = json.loads((PASTA_MODELOS / "resumo_avaliacao_final.json").read_text(encoding="utf-8"))
    ref = original["metricas_teste"]
    diferencas = {k: abs(metricas[k] - ref[k]) for k in ref}
    print("maior diferença para o experimento original:", f"{max(diferencas.values()):.2e}")
    if max(diferencas.values()) > 1e-6:
        sys.exit("As métricas NÃO batem com o experimento original. Modelo não foi salvo.")

    joblib.dump(modelo, PASTA_MODELOS / "melhor_modelo.joblib")

    meta = json.loads((PASTA_MODELOS / "metadados_modelo.json").read_text(encoding="utf-8"))
    meta.update(
        {
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
            "scipy_version": scipy.__version__,
            "python_version": sys.version.split()[0],
            "observacao": (
                "Re-exportado com src/reexportar_modelo.py a partir da mesma configuração "
                "e dos mesmos dados do experimento original (scikit-learn 1.6.1)."
            ),
        }
    )
    (PASTA_MODELOS / "metadados_modelo.json").write_text(
        json.dumps(meta, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print("Modelo e metadados salvos em app/modelos/")


if __name__ == "__main__":
    main()
