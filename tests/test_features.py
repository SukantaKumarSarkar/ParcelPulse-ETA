import pandas as pd
import numpy as np
from prediction import SAMPLE, make_features, FEATURES, out_of_domain, predict

def test_sample():
 x,dt=make_features(pd.DataFrame([SAMPLE])); assert list(x.columns)==FEATURES; assert abs(x.iloc[0].courier_destination_distance_km-3.31436)<1e-5; assert x.iloc[0].accept_weekday==6; assert x.iloc[0].is_weekend==1; assert not out_of_domain(x).iloc[0]
def test_missing():
 x,_=make_features(pd.DataFrame([{**SAMPLE,'accept_gps_lat':None,'accept_gps_lng':None,'aoi_type':5}])); assert np.isnan(x.iloc[0].courier_destination_distance_km); assert x.iloc[0].is_valid_accept_gps==0; assert x.iloc[0].aoi_type_grouped=='Other'
def test_invalid():
 try: make_features(pd.DataFrame([{**SAMPLE,'lat':100}]))
 except ValueError: return
 raise AssertionError('Invalid latitude accepted')
def test_prediction_contract():
 class Dummy:
  def predict(self,x): return np.full(len(x),90.)
 r,_=predict(Dummy(),pd.DataFrame([SAMPLE])); assert r.iloc[0].estimated_arrival_local=='2022-09-25 09:38:00'
