Neural Network Readmission Prediction

This project contains a Jupyter notebook `Neural_Network_Readmission.ipynb` that demonstrates building an ANN to predict 30-day readmission from `healthcare_readmission_dataset.csv`.

Quick start:

1. Create and activate a Python environment (recommended Python 3.8+).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter Lab/Notebook and open `Neural_Network_Readmission.ipynb`.

Notes:
- The notebook includes EDA, preprocessing, a manual forward-pass demonstration, baseline Keras model training, simple hyperparameter experiments, and recommended next steps for deployment and validation.
- Ensure `healthcare_readmission_dataset.csv` is in the same directory as the notebook.

## Model Findings & Recommendations
- Data: 5,000 rows, 15 columns, no missing values; target roughly balanced (46% readmitted). Preprocessing uses median-imputed + standardized numeric features and one-hot encoded categoricals (3,520 features).
- Best performing ANN: 1 hidden layer (64 ReLU, sigmoid output), lr=0.001, batch_size=32, no L2/dropout. Validation AUC ≈ 0.708; test AUC ≈ 0.672. Strong overfitting if trained longer; keep early stopping + ReduceLROnPlateau.
- Operational guidance: use calibrated probabilities and tune decision thresholds to local costs; expect the model to serve as a triage aid rather than a sole decision-maker.
- Care pathways for high-risk discharges: nurse navigator outreach, medication reconciliation, early follow-up scheduling; reinforce discharge plans for chronic-condition and multi-admission patients; offer telehealth for transport barriers.
- Governance: monitor drift and fairness across insurance type, chronic condition, and smoker status; recalibrate periodically; add domain features (e.g., prior ED visits, social determinants) and perform prospective validation before deployment.
