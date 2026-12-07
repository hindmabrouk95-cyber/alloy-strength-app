# Alloy Tensile Strength Predictor

Files
- app.py                  Streamlit app (UI + CSS)
- best_model.pkl          Best model (polynomial regression, degree 2) saved by the notebook
- model_info.json         Input ranges + metrics used by the app
- requirements.txt        Python dependencies
- Alloy_Strength_Synthetic.csv  (training data, optional)

Run
    pip install -r requirements.txt
    streamlit run app.py

Note: best_model.pkl was saved with scikit-learn 1.9.1. If you re-run the notebook
on Colab, replace best_model.pkl and model_info.json with the files it downloads,
so the model and the scikit-learn version match.
