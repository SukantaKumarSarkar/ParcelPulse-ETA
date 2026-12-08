from pathlib import Path
from datetime import date,time
import pandas as pd
import streamlit as st
from prediction import SAMPLE, RAW, REGIONS, AOI, load_model, predict, explain

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='ParcelPulse ETA',page_icon='📦',layout='wide')
st.markdown('''<style>
.block-container{max-width:1160px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{border-right:1px solid #243448}
[data-testid="stMetric"]{background: #142337;border:1px solid #263b50;padding:16px;border-radius:14px}
.hero{background:linear-gradient(110deg,#142a45,#143b40);border:1px solid #305265;border-radius:18px;padding:26px;margin-bottom:20px}
.hero h1{font-size:2.6rem;margin:0;color:#f5fbff}.hero p{color:#c3dae5;margin:8px 0 0}
</style>''',unsafe_allow_html=True)
@st.cache_resource(show_spinner='Loading trained Random Forest...')
def get_model(): return load_model(ROOT/'models/optimized_models.pkl')

def model_or_error():
    try: return get_model()
    except Exception as e:
        st.error(f'Cannot load trained model: {e}'); st.info('Run pip install -r requirements.txt in a fresh Python 3.13 environment. No simulated prediction will be shown.'); return None

def header(kicker,title,subtitle):
    st.caption(kicker); st.title(title); st.write(subtitle)

def download(df,label='Download CSV',name='predictions.csv'):
    st.download_button(label,df.to_csv(index=False).encode('utf-8'),name,'text/csv')

def summary():
    st.markdown('<div class="hero"><small>PARCELPULSE / RESEARCH PROTOTYPE</small><h1>Delivery intelligence, simplified.</h1><p>Machine learning for last-mile parcel ETA in Jilin, China.</p></div>',unsafe_allow_html=True)
    c=st.columns(4)
    for col,(label,value) in zip(c,[('Valid records','31,365'),('Test MAE','81.46 min'),('Test RMSE','119.34 min'),('Test R²','0.2682')]): col.metric(label,value)
    st.subheader('How it works'); st.write('Delivery input → feature engineering → fitted preprocessing → optimized Random Forest → ETA and explanation.')
    l,r=st.columns(2)
    with l:
        st.subheader('Model profile'); st.table(pd.DataFrame({'Property':['Estimator','Trees','Max depth','Training / test','Input / transformed features'],'Value':['Random Forest','200','20','25,092 / 6,273','13 / 27']}))
    with r:
        st.subheader('Deployment readiness'); st.write('The original trained model bundle is included. Check its status before running predictions.')
        if st.button('Check model connection'):
            m=model_or_error()
            if m is not None:
                try: predict(m,pd.DataFrame([SAMPLE])); st.success('Model loaded and sample prediction succeeded.')
                except Exception as e: st.error(str(e))
    st.warning('Research prototype, not a guaranteed ETA. MAE is a historical average error, not a confidence interval. Performance outside Jilin has not been validated.')

def single():
    header('01 / PREDICTION','Estimate delivery time','Enter parcel destination, courier location and local acceptance time. Defaults are illustrative Jilin inputs.')
    with st.form('delivery'):
        a,b=st.columns(2)
        with a:
            region=st.selectbox('Region ID',REGIONS); aoi=st.selectbox('AOI type',AOI,index=10,help='Rare codes 5, 8 and 11 were grouped as Other during training.'); day=st.date_input('Acceptance date',date(2022,9,25)); clock=st.time_input('Acceptance time',time(8,8))
        with b:
            lat=st.number_input('Destination latitude',-90.,90.,43.84112,format='%.5f'); lng=st.number_input('Destination longitude',-180.,180.,126.56526,format='%.5f'); clat=st.number_input('Courier latitude',-90.,90.,43.87092,format='%.5f'); clng=st.number_input('Courier longitude',-180.,180.,126.56614,format='%.5f'); missing=st.checkbox('Courier GPS unavailable (model imputes missing values)')
        submitted=st.form_submit_button('Predict delivery ETA',type='primary',use_container_width=True)
    if submitted:
        st.session_state.pop('last',None)
        m=model_or_error()
        if m is not None:
            raw=pd.DataFrame([dict(lng=lng,lat=lat,accept_gps_lng=None if missing else clng,accept_gps_lat=None if missing else clat,region_id=region,aoi_type=aoi,accept_datetime=f'{day} {clock}')])
            try:
                result,x=predict(m,raw); st.session_state.last=(result,x); st.session_state.setdefault('history',[]).append(result)
            except Exception as e: st.error(str(e))
    if 'last' not in st.session_state: return
    result,x=st.session_state.last; row=result.iloc[0]; st.subheader('Latest successful prediction')
    n=round(row.predicted_minutes); a,b,c=st.columns(3); a.metric('Estimated duration',f'{n//60} h {n%60} min'); b.metric('Estimated arrival',row.estimated_arrival_local[11:16]); c.metric('Straight-line distance','Unknown' if pd.isna(row.distance_km) else f'{row.distance_km:.2f} km'); st.caption('Arrival date/time (local): '+row.estimated_arrival_local)
    if row.outside_observed_coordinate_range: st.warning('Coordinates fall outside the observed training-data bounding ranges. ETA reliability is unknown.')
    if not row.gps_valid: st.warning('Courier GPS invalid or unavailable. Fitted imputation is used for missing coordinates/distance.')
    st.caption('Held-out test MAE: 81.46 min. This is not a prediction-specific uncertainty range.')
    with st.expander('Model inputs (13 engineered features)'): st.dataframe(x,use_container_width=True)
    points=[{'lat':float(row.lat),'lon':float(row.lng),'label':'Destination','color':'#36c0ff'}]
    if row.gps_valid: points.append({'lat':float(row.accept_gps_lat),'lon':float(row.accept_gps_lng),'label':'Courier at acceptance','color':'#40d5a8'})
    st.map(pd.DataFrame(points),latitude='lat',longitude='lon',color='color',size=70); st.caption('Blue = destination; green = courier. No road route or live tracking.')
    download(result)
    if st.button('Explain this prediction (SHAP)'):
        m=model_or_error()
        if m is not None:
            try:
                with st.spinner('Calculating tree SHAP values...'): base,contrib=explain(m,x)
                st.metric('SHAP baseline',f'{base:.2f} min'); st.caption('Positive contributions increase the ETA; negative contributions decrease it. Associations are not causal.')
                st.bar_chart(contrib.head(12).set_index('Feature')); st.dataframe(contrib,use_container_width=True)
            except Exception as e: st.error(f'Local explanation unavailable: {e}')

def batch():
    header('02 / BATCH','Batch prediction','Upload a CSV with the seven raw input columns. Courier coordinates may be blank; dates use local time.')
    download(pd.DataFrame([SAMPLE]),'Download sample CSV','sample_input.csv')
    f=st.file_uploader('Input CSV',type='csv')
    if f is None: return
    try: df=pd.read_csv(f,dtype={'region_id':str,'aoi_type':str}); st.dataframe(df.head(20),use_container_width=True)
    except Exception as e: st.error(str(e)); return
    if len(df)>10000: st.error('Limit: 10,000 rows per batch.'); return
    if st.button('Run batch prediction',type='primary'):
        m=model_or_error()
        if m is not None:
            try:
                result,_=predict(m,df); st.session_state.batch=(f.name,f.getvalue(),result)
            except Exception as e: st.session_state.pop('batch',None); st.error(str(e))
    saved=st.session_state.get('batch')
    if saved and saved[:2]==(f.name,f.getvalue()):
        result=saved[2]; a,b,c=st.columns(3); a.metric('Predictions',len(result)); b.metric('Average ETA',f'{result.predicted_minutes.mean():.1f} min'); c.metric('Outside coordinate range',int(result.outside_observed_coordinate_range.sum())); st.dataframe(result,use_container_width=True); download(result,'Download batch results','batch_predictions.csv')

def performance():
    header('03 / EVALUATION','Model performance','Reported metrics from the supplied notebook — chronological test set, 6,273 records.')
    data=[('Random Forest',84.337102,122.175746,.232936),('XGBoost',86.899640,120.167580,.257945),('Extra Trees',88.738941,124.091937,.208686),('HistGradient Boosting',91.529072,122.225219,.232315),('Gradient Boosting',95.934272,126.955875,.171739),('KNN',96.171688,135.023485,.063128),('Support Vector Regression',99.745770,135.491304,.056625),('Ridge Regression',104.423169,135.530735,.056076),('Linear Regression',104.499242,135.689184,.053867),('Neural Network (MLP)',104.885490,131.755587,.107929),('Decision Tree',105.402838,160.189827,-.318656)]
    opt=pd.DataFrame([('Random Forest',81.4567,119.336125,.268178),('XGBoost',90.39539,122.111644,.233741),('HistGradient Boosting',91.529072,122.225219,.232315)],columns=['Model','MAE','RMSE','R²'])
    st.subheader('Optimized models'); st.dataframe(opt.round(4),hide_index=True,use_container_width=True); st.bar_chart(opt.set_index('Model')[['MAE','RMSE']]); st.metric('Random Forest MAE improvement','3.42%','-2.88 minutes',delta_color='inverse')
    st.subheader('Baseline models'); base=pd.DataFrame(data,columns=opt.columns); st.dataframe(base.round(4),hide_index=True,use_container_width=True); st.bar_chart(base.set_index('Model')['MAE']); st.caption('MAE and RMSE are minutes; lower is better. R² is not classification accuracy.')
    st.subheader('Error analysis'); st.dataframe(pd.DataFrame({'Actual duration':['0–100 min','100–200 min','200–400 min','Above 400 min'],'Samples':[1481,2015,2197,580],'MAE':[72.5096,57.6951,63.7361,253.9777]}),hide_index=True,use_container_width=True)
    for name,caption in [('actual_vs_predicted','Actual vs predicted duration'),('residuals','Residual distribution')]: st.image(str(ROOT/'assets'/f'{name}.png'),caption=caption)

def research():
    header('04 / EXPLAINABILITY','Explainable AI','Global SHAP plots from the original experiment. For a new parcel, use Explain this prediction on the ETA page.')
    for name,caption in [('shap_importance','Global SHAP feature importance'),('shap_summary','SHAP summary'),('shap_interaction','SHAP feature interactions')]: st.image(str(ROOT/'assets'/f'{name}.png'),caption=caption)
    st.info('These saved research plots describe a sample of the original dataset, not live predictions or causal effects.')

def history():
    header('05 / HISTORY','Prediction history','Single predictions from this browser session only. No database or persistent tracking.')
    rows=st.session_state.get('history',[])
    if not rows: st.info('No predictions yet.'); return
    result=pd.concat(rows,ignore_index=True); st.dataframe(result,use_container_width=True); download(result,'Download history','history.csv')
    if st.button('Clear session history'): st.session_state.history=[]; st.rerun()

with st.sidebar:
    st.title('📦 ParcelPulse'); st.caption('ETA / Research prototype'); page=st.radio('Workspace',['Overview','ETA prediction','Batch prediction','Model performance','Explainable AI','History'],label_visibility='collapsed'); st.divider(); st.caption('Jilin · LaDe-D · Optimized Random Forest'); st.caption('Model outputs are estimates, not guarantees.')
{'Overview':summary,'ETA prediction':single,'Batch prediction':batch,'Model performance':performance,'Explainable AI':research,'History':history}[page]()
