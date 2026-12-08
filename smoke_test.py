from pathlib import Path
import pandas as pd
from prediction import load_model, predict, SAMPLE
m=load_model(Path(__file__).parent/'models/optimized_models.pkl')
result,_=predict(m,pd.DataFrame([SAMPLE])); print(result[['predicted_minutes','estimated_arrival_local']].to_string(index=False)); print('Real model inference passed.')
