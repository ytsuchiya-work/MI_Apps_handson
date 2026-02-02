import streamlit as st
import pandas as pd
import requests
import json
import os

st.set_page_config(layout="wide")

st.header("Materials Informatics ")

# 入力項目
st.subheader("原材料の配合比率")

# セッション状態の初期化
if 'material_a' not in st.session_state:
    st.session_state.material_a = 33.33
if 'material_b' not in st.session_state:
    st.session_state.material_b = 33.33
if 'material_c' not in st.session_state:
    st.session_state.material_c = 33.34

col1, col2, col3 = st.columns(3)

with col1:
    material_a = st.slider("原材料A (%)", min_value=0.0, max_value=100.0, 
                           value=st.session_state.material_a, step=0.01, format="%.2f", 
                           key="slider_a")
    calc_a_button = st.button("自動計算", key="calc_a", use_container_width=True)

with col2:
    material_b = st.slider("原材料B (%)", min_value=0.0, max_value=100.0, 
                           value=st.session_state.material_b, step=0.01, format="%.2f", 
                           key="slider_b")
    calc_b_button = st.button("自動計算", key="calc_b", use_container_width=True)

with col3:
    material_c = st.slider("原材料C (%)", min_value=0.0, max_value=100.0, 
                           value=st.session_state.material_c, step=0.01, format="%.2f", 
                           key="slider_c")
    calc_c_button = st.button("自動計算", key="calc_c", use_container_width=True)

# ボタンが押された場合の処理
if calc_a_button:
    st.session_state.material_a = max(0.0, min(100.0, 100.0 - material_b - material_c))
    st.rerun()
elif calc_b_button:
    st.session_state.material_b = max(0.0, min(100.0, 100.0 - material_a - material_c))
    st.rerun()
elif calc_c_button:
    st.session_state.material_c = max(0.0, min(100.0, 100.0 - material_a - material_b))
    st.rerun()
else:
    # ボタンが押されていない場合のみ、スライダーの値をセッション状態に保存
    st.session_state.material_a = material_a
    st.session_state.material_b = material_b
    st.session_state.material_c = material_c

# 合計の確認表示
total = material_a + material_b + material_c
if abs(total - 100.0) < 0.01:
    st.success(f"合計: {material_a:.2f}% + {material_b:.2f}% + {material_c:.2f}% = {total:.2f}%")
else:
    st.warning(f"合計: {material_a:.2f}% + {material_b:.2f}% + {material_c:.2f}% = {total:.2f}% (合計が100%ではありません)")

# 認証設定
st.divider()
with st.expander("🔐 Databricks認証設定", expanded=False):
    databricks_token = st.text_input("Databricks APIトークン", value=f"{databricks_token}", type="password", help="Databricksワークスペースのアクセストークンを入力してください")

# シミュレーションボタン
st.divider()
if st.button("計算", type="primary", use_container_width=True):
    st.subheader("計算結果")
    
    # 入力値の表示
    result_data = pd.DataFrame({
        "原材料": ["原材料A", "原材料B", "原材料C", "合計"],
        "配合比率 (%)": [f"{material_a:.2f}", f"{material_b:.2f}", f"{material_c:.2f}", f"{material_a + material_b + material_c:.2f}"],
        "小数値": [f"{material_a/100:.4f}", f"{material_b/100:.4f}", f"{material_c/100:.4f}", f"{(material_a + material_b + material_c)/100:.4f}"]
    })
    st.table(result_data)
    
    # Databricksモデルサービングエンドポイントに送信
    st.divider()
    st.subheader("📊 モデル予測結果")
    
    if not databricks_token:
        st.warning("⚠️ Databricks APIトークンが設定されていません。認証設定でトークンを入力してください。")
    else:
        with st.spinner("モデルサービングエンドポイントに送信中..."):
            try:
                # エンドポイントURL
                endpoint_url = "https://e2-demo-tokyo.cloud.databricks.com/serving-endpoints/mii-endpoint/invocations"
                
                # リクエストヘッダー
                headers = {
                    "Authorization": f"Bearer {databricks_token}",
                    "Content-Type": "application/json"
                }
                
                # 入力データ（配合比率を小数値で送信）
                payload = {
                    "dataframe_records": [
                        {
                            "Comp_A": material_a / 100,
                            "Comp_B": material_b / 100,
                            "Comp_C": material_c / 100
                        }
                    ]
                }
                
                # APIリクエスト
                response = requests.post(endpoint_url, headers=headers, json=payload, timeout=30)
                
                # レスポンスの処理
                if response.status_code == 200:
                    result = response.json()
                    st.success("✅ 予測に成功しました")
                    
                    # pred_phaseを抽出して表示
                    pred_phase = None
                    if "predictions" in result:
                        predictions = result["predictions"]
                        if isinstance(predictions, list) and len(predictions) > 0:
                            if isinstance(predictions[0], dict) and "pred_phase" in predictions[0]:
                                pred_phase = predictions[0]["pred_phase"]
                            else:
                                pred_phase = predictions[0]
                        elif isinstance(predictions, dict) and "pred_phase" in predictions:
                            pred_phase = predictions["pred_phase"]
                        else:
                            pred_phase = predictions
                    
                    # pred_phaseの表示
                    if pred_phase is not None:
                        st.divider()
                        col_result1, col_result2 = st.columns(2)
                        with col_result1:
                            st.metric("予測フェーズ (pred_phase)", pred_phase)
                        with col_result2:
                            # 入力データの要約
                            st.info(f"入力: Comp_A={material_a/100:.4f}, Comp_B={material_b/100:.4f}, Comp_C={material_c/100:.4f}")
                    else:
                        st.warning("⚠️ pred_phaseが見つかりませんでした")
                        
                else:
                    st.error(f"❌ エラーが発生しました (ステータスコード: {response.status_code})")
                    st.error(f"エラー内容: {response.text}")
                    
            except requests.exceptions.Timeout:
                st.error("❌ リクエストがタイムアウトしました。")
            except requests.exceptions.RequestException as e:
                st.error(f"❌ リクエストエラー: {str(e)}")
            except Exception as e:
                st.error(f"❌ 予期しないエラーが発生しました: {str(e)}")


