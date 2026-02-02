# Databricks notebook source
# MAGIC %pip install mlflow

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

# データ処理（os, time, numpy, pandas）、前処理・学習・評価（scikit-learn系）、モデル管理（mlflow系）をimport
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
from sklearn.utils.validation import check_is_fitted

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature

# モデル名・予測テーブル名・CSVパスを定義、CSVの存在を確認
MODEL_NAME_CLS = f"{CATALOG}.{SCHEMA}.mi_phase_logreg"
PRED_TABLE      = f"{CATALOG}.{SCHEMA}.mi_predictions"
CSV_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/materials.csv"
assert os.path.exists(CSV_PATH), f"CSVが見つかりません: {CSV_PATH}"

# 指定したカタログとスキーマが存在しなければ、Spark SQLで新規作成 ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA  IF NOT EXISTS {CATALOG}.{SCHEMA}")

print(f"✅ CATALOG: {CATALOG}, SCHEMA: {SCHEMA}")

# COMMAND ----------

# CSVを読み込み、成分比Comp_A/B/Cを合計1になるよう正規化し、正しく正規化されたか検証

df = pd.read_csv(CSV_PATH)

id_col = "Sample_ID"
comp_cols = ["Comp_A", "Comp_B", "Comp_C"]
target_cls = "Crystal_Phase"

df[comp_cols] = df[comp_cols].div(df[comp_cols].sum(axis=1), axis=0)

assert np.allclose(
    df[comp_cols].sum(axis=1).values,
    1.0,
    atol=1e-3
), "Comp_A/B/C の合計が1になるように正規化してください。"

# CLR変換関数を定義し、対数正規化で中心化後、FunctionTransformerとして前処理に使える形にする

def clr_transform(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Z = np.log(X + eps)
    gm = Z.mean(axis=1, keepdims=True)
    return Z - gm

clr_transformer = FunctionTransformer(clr_transform, feature_names_out="one-to-one")

# 成分列にCLR変換・標準化・多項式展開を行うパイプラインを定義し、ColumnTransformerで適用

comp_pipeline = Pipeline([
    ("clr", clr_transformer),
    ("scale", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
])

proc_pipeline = Pipeline([
    ("scale", StandardScaler()),
])

preprocess = ColumnTransformer([
    ("comp", comp_pipeline, comp_cols)
], remainder="drop")

# 成分データを学習・評価用に分割し、前処理付きロジスティック回帰分類パイプラインを定義

X = df[comp_cols]
y_cls = df[target_cls]
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X, y_cls, test_size=0.2, random_state=42, stratify=y_cls)

classifier = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
])

# MLflowで分類モデルを学習・評価し、精度・F1を記録、シグネチャ付きでモデルを登録

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

with mlflow.start_run(run_name="UC-CLS-MI-Phase-LogReg") as run_cls:
    classifier.fit(X_train_cls, y_train_cls)
    pred_cls = classifier.predict(X_test_cls)
    acc = accuracy_score(y_test_cls, pred_cls)
    f1  = f1_score(y_test_cls, pred_cls, average="weighted")

    mlflow.log_params({"model": "LogisticRegression", "class_weight": "balanced"})
    mlflow.log_metrics({"ACC": acc, "F1_weighted": f1})

    sig_cls = infer_signature(X_train_cls, classifier.predict(X_train_cls))
    mlflow.sklearn.log_model(
        sk_model=classifier,
        artifact_path="model_classifier",
        signature=sig_cls,
        input_example=X_train_cls.head(2)
    )

# MLflowで学習済みモデルをUCに登録し、エイリアスStagingを設定して登録結果を出力

model_uri_cls = f"runs:/{run_cls.info.run_id}/model_classifier"
cls_ver = mlflow.register_model(model_uri=model_uri_cls, name=MODEL_NAME_CLS)

time.sleep(3)
client.set_registered_model_alias(name=MODEL_NAME_CLS, alias="Staging", version=cls_ver.version)

print(f"✅ Registered to UC: {MODEL_NAME_CLS} v{cls_ver.version} (alias=Staging), ACC={acc:.3f}, F1={f1:.3f}")

# 登録済み分類モデルをStaging版で読み込み、予測と確率を算出し、例外時はスキップ

loaded_cls = mlflow.sklearn.load_model(f"models:/{MODEL_NAME_CLS}@Staging")

pred_phase    = loaded_cls.predict(X)

phase_prob = None
try:
    proba = loaded_cls.predict_proba(X)
    phase_prob = proba.max(axis=1)
except Exception:
    pass

# 予測結果をDataFrame化し、信頼度を追加してSparkテーブルに保存、結果を表示・更新完了を出力

pred_df = pd.DataFrame({
    id_col: df[id_col].values if id_col in df.columns else np.arange(len(df)),
    "pred_phase":    pred_phase.astype(str),
})

if phase_prob is not None:
    pred_df["pred_phase_confidence"] = phase_prob.astype(float)

pred_sdf = spark.createDataFrame(pred_df)
pred_sdf.write.mode("overwrite").saveAsTable(PRED_TABLE)

display(spark.table(PRED_TABLE))
print(f"✅ 推論テーブルを作成/更新: {PRED_TABLE}")
