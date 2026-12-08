# ParcelPulse ETA — GitHub browser upload edition

The original trained model has been losslessly gzip-compressed and split into two parts to stay below GitHub browser upload limits. The app reconstructs the original model in a temporary file, checks SHA-256, and loads it. Do not rename the parts. Upload the contents of this folder to the repository root (app.py must be at the root). Use Python 3.13 and requirements.txt on Streamlit Community Cloud. No live deployment or real model inference was verified in the build environment.

# ParcelPulse ETA
Streamlit research prototype using the exact supplied optimized model bundle (not retrained or simulated). Source notebook: `ParcelPulse_ETA_Machine_Learning_Project.ipynb`, saved cells 34–45, 164–166, 214, 219, 224 and plots 105,108,184,195,201 (zero-based cell indexes). Model: `optimized_models.pkl`, Drive file ID `16qsXxYQn0d_mP69vBUzndmWQlSjkPwbU`. The bundled model checksum is checked before loading. Do not load models from untrusted sources.

## Windows / VS Code
Install Python 3.13 (with Python Launcher). Extract the complete ZIP, open the extracted ParcelPulse_ETA directory in VS Code, then run these commands in its terminal:

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Alternatively double-click START_WINDOWS.bat. Open http://localhost:8501 in a browser if it does not open automatically. Internet is required for the first dependency installation. The model is included, so no additional Drive login or training is needed. On Linux/macOS use `python3.13 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, `.venv/bin/python -m streamlit run app.py`.

## Test real inference
After installation, run `.venv\Scripts\python.exe smoke_test.py` on Windows (or `.venv/bin/python smoke_test.py` elsewhere). A real finite model prediction should appear. If the original model cannot deserialize, use the Colab export fallback below. The authoring environment had scikit-learn 1.8.0 instead of 1.6.1 and no Streamlit/dill; dependency installation was unavailable. Real inference and live Streamlit UI were not verified here; feature engineering and source syntax were tested. No fake predictions are substituted.

## Colab export fallback (only if load fails)
In the original notebook's working runtime, execute:
```
import joblib, hashlib, sklearn
from google.colab import files
print(sklearn.__version__)
source='/content/drive/MyDrive/ParcelPulse_ETA/optimized_models.pkl'
rf=joblib.load(source)['Random Forest']
joblib.dump(rf,'optimized_models.pkl',compress=3)
with open('optimized_models.pkl','rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
open('optimized_models.sha256','w').write(digest+'\n')
files.download('optimized_models.pkl')
files.download('optimized_models.sha256')
```
Replace the two matching files in the app's `models/` folder with the exported pair. Keep the original backup. Use the exact scikit-learn version from the original model/runtime; recorded training version is 1.6.1. Extracting only the RF also removes the need to deserialize unrelated optimized estimators.

## App functionality
Overview, single ETA, straight-line GPS map, CSV batch prediction, notebook-derived metrics and error charts, global SHAP and optional local SHAP, session history and result CSV downloads. The sample uses Jilin coordinates; region and AOI are numeric category IDs, not assumed neighborhood names. Missing or near-zero GPS is handled as in training; Haversine distance is not road distance. User data is held only in the Streamlit session; no database. Map tiles may be retrieved from an external provider.

## Scope / limitations
Original model was trained on Jilin, China, using 2022 data. Test MAE 81.4567 min; RMSE 119.336125 min; R² 0.268178. No live traffic or commercial ETA guarantee; no generalization proof outside Jilin. The coordinate warning uses observed bounds, not a formal distribution shift test. Saved metrics are not recomputed and no actual delivery time is used as input. Training, hyperparameter tuning, model selection and preprocessing are unchanged. No public cloud deployment has been performed. For cloud deployment, use a private repository or authorized hosting, preferably export only the RF with compression first; do not commit confidential data or model files without permission.
