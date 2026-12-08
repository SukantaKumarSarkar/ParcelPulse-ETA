"""Inference schema reproduced from the supplied ParcelPulse training notebook."""
from pathlib import Path
import hashlib
import gzip
import tempfile
import shutil
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn

FEATURES = ['lng','lat','accept_gps_lng','accept_gps_lat','courier_destination_distance_km','accept_hour','accept_day','accept_weekday','accept_month','is_weekend','is_valid_accept_gps','region_id_cat','aoi_type_grouped']
RAW = ['lng','lat','accept_gps_lng','accept_gps_lat','region_id','aoi_type','accept_datetime']
REGIONS = ['31','53','129','165']
AOI = ['0','1','2','3','4','7','9','10','12','13','14','Other']
RARE = {'5','8','11'}
EXPECTED_SKLEARN = '1.6.1'
SAMPLE = dict(lng=126.56526,lat=43.84112,accept_gps_lng=126.56614,accept_gps_lat=43.87092,region_id='31',aoi_type='14',accept_datetime='2022-09-25 08:08:00')

def _category(x):
    if pd.isna(x): return ''
    s=str(x).strip()
    try:
        f=float(s)
        if np.isfinite(f) and f.is_integer(): return str(int(f))
    except (ValueError,OverflowError): pass
    return s

def make_features(raw):
    missing = set(RAW)-set(raw.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    if raw.empty: raise ValueError('No rows to predict.')
    d=raw[RAW].copy().reset_index(drop=True)
    for c in RAW[:4]:
        src=d[c]
        parsed=pd.to_numeric(src,errors='coerce')
        bad=parsed.isna() & src.notna() & src.astype(str).str.strip().ne('')
        if bad.any(): raise ValueError(f'{c}: non-numeric value at row {int(np.flatnonzero(bad)[0])+1}.')
        lim=180 if 'lng' in c else 90
        if (parsed.abs()>lim).any(): raise ValueError(f'{c}: coordinate outside ±{lim}.')
        d[c]=parsed.astype(float)
    if d[['lng','lat']].isna().any().any(): raise ValueError('Destination coordinates are required.')
    dt=pd.to_datetime(d.accept_datetime,errors='coerce',format='mixed')
    if dt.isna().any(): raise ValueError('Use a valid local acceptance datetime (YYYY-MM-DD HH:MM:SS).')
    if not hasattr(dt,'dt') or dt.dt.tz is not None: raise ValueError('Use local clock time without timezone offsets.')
    region=d.region_id.map(_category); aoi=d.aoi_type.map(_category).replace({x:'Other' for x in RARE})
    if not region.isin(REGIONS).all(): raise ValueError('Region IDs must be: '+', '.join(REGIONS))
    if not aoi.isin(AOI).all(): raise ValueError('Unknown AOI type. Allowed grouped codes: '+', '.join(AOI)+'; raw 5, 8 and 11 map to Other.')
    valid=d.accept_gps_lng.notna() & d.accept_gps_lat.notna() & (d.accept_gps_lng.abs()>=1) & (d.accept_gps_lat.abs()>=1)
    lat1,lon1,lat2,lon2=[np.radians(d[c]) for c in ['accept_gps_lat','accept_gps_lng','lat','lng']]
    a=np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    distance=(6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))).where(valid,np.nan)
    result=d[RAW[:4]].copy()
    result['courier_destination_distance_km']=distance
    result['accept_hour']=dt.dt.hour; result['accept_day']=dt.dt.day; result['accept_weekday']=dt.dt.dayofweek; result['accept_month']=dt.dt.month
    result['is_weekend']=(dt.dt.dayofweek>=5).astype(int); result['is_valid_accept_gps']=valid.astype(int)
    result['region_id_cat']=region; result['aoi_type_grouped']=aoi
    return result[FEATURES],dt

def out_of_domain(x):
    return ~(x.lng.between(126.41956,126.81905)&x.lat.between(43.68460,44.22335)) | (x.is_valid_accept_gps.eq(1)&~(x.accept_gps_lng.between(126.41956,126.62885)&x.accept_gps_lat.between(43.68460,43.94521)))

def load_model(path):
    if sklearn.__version__ != EXPECTED_SKLEARN:
        raise RuntimeError(f'Model was saved with scikit-learn {EXPECTED_SKLEARN}; installed {sklearn.__version__}. Install requirements.txt in a fresh environment.')
    path=Path(path)
    hashfile=path.with_suffix('.sha256')
    if not hashfile.is_file(): raise RuntimeError('Missing model checksum file.')
    expected=hashfile.read_text().strip()
    def checked_load(f):
        actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected: raise RuntimeError('Model checksum mismatch; restore the original trusted bundle.')
        f.seek(0)
        return joblib.load(f)
    # Only load the bundled original trusted model, never user uploads.
    if path.is_file():
        with path.open('rb') as f: obj=checked_load(f)
    else:
        parts=sorted(path.parent.glob(path.name+'.gz.part*'))
        if [p.name for p in parts] != [path.name+'.gz.part01',path.name+'.gz.part02']:
            raise FileNotFoundError('Upload both original model parts in models/.')
        with tempfile.TemporaryFile() as compressed, tempfile.TemporaryFile() as raw:
            for part in parts:
                with part.open('rb') as f: shutil.copyfileobj(f,compressed)
            compressed.seek(0)
            with gzip.GzipFile(fileobj=compressed,mode='rb') as f: shutil.copyfileobj(f,raw)
            raw.seek(0)
            obj=checked_load(raw)
    model=obj['Random Forest'] if isinstance(obj,dict) else obj
    if list(model.feature_names_in_)!=FEATURES or set(model.named_steps)!= {'preprocessor','model'}:
        raise RuntimeError('Unexpected model schema.')
    return model

def predict(model,raw):
    x,dt=make_features(raw)
    values=np.asarray(model.predict(x),dtype=float)
    if values.shape!=(len(x),) or not np.isfinite(values).all() or (values<0).any(): raise RuntimeError('Model returned invalid duration.')
    result=raw.reset_index(drop=True).copy()
    result['distance_km']=x.courier_destination_distance_km.round(3)
    result['gps_valid']=x.is_valid_accept_gps.astype(bool)
    result['outside_observed_coordinate_range']=out_of_domain(x)
    result['predicted_minutes']=values.round(2)
    result['estimated_arrival_local']=(dt+pd.to_timedelta(values,unit='m')).dt.strftime('%Y-%m-%d %H:%M:%S')
    return result,x

def explain(model,x):
    import shap
    pre=model.named_steps['preprocessor']; tree=model.named_steps['model']; z=pre.transform(x)
    if hasattr(z,'toarray'): z=z.toarray()
    ex=shap.TreeExplainer(tree,feature_perturbation='tree_path_dependent')
    vals=np.asarray(ex.shap_values(z,check_additivity=True)).reshape(-1)
    base=float(np.asarray(ex.expected_value).reshape(-1)[0])
    return base,pd.DataFrame({'Feature':pre.get_feature_names_out(),'Contribution (min)':vals}).sort_values('Contribution (min)',key=lambda s:s.abs(),ascending=False)
