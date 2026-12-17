# Lean segmentation POC (synthetic data only)

Order: `01_Lean_EDA_Feature_Engineering.ipynb` -> `02_Lean_Clustering_SHAP_LLM.ipynb` -> `streamlit run app.py`

* Needs the folder `synthetic_cards_v4/` one level up (or next to this folder). `pip install -r requirements.txt`.
* Notebook 1 writes `data/df_features.parquet`, `df_model_input.parquet`, `preprocessor.joblib`.
* Notebook 2 writes `data/df_segments.*`, profiles, micro-segments and `segmentation_bundle.joblib`.
* `llm_module.py`: payload builder and prompts. Azure OpenAI is used when `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` are set (optional `AZURE_OPENAI_API_VERSION`); otherwise an offline template is used. Send synthetic data only.
* All DataFrame variables start with `df_`.
