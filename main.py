from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import spacy
from datetime import datetime
from sqlalchemy import create_engine

import data_loader
import features
import config

DATA_SOURCE = 'KAGGLE' 

app = FastAPI(title=f"Event Recommendation API ({DATA_SOURCE})")

artifacts = {}
static_data = {}
nlp = None


def preprocess_text_spacy(texts):
    clean_texts = []
    if isinstance(texts, str):
        texts = [texts]
    
    texts = [str(t) if pd.notnull(t) else '' for t in texts]
    
    if nlp is None:
        return texts 

    for doc in nlp.pipe(texts, batch_size=50, n_process=1):
        tokens = []
        for token in doc:
            if not token.is_stop and not token.is_punct and token.is_alpha:
                if token.pos_ == "PROPN":
                    tokens.append(token.lemma_)
                else:
                    tokens.append(token.lemma_.lower())
        clean_texts.append(" ".join(tokens))
    return clean_texts


@app.on_event("startup")
def startup_event():
    global nlp
    
    if DATA_SOURCE == 'WEB_APP':
        try:
            nlp = spacy.load("pl_core_news_lg", disable=['parser', 'ner'])
        except OSError:
            spacy.cli.download("pl_core_news_lg")
            nlp = spacy.load("pl_core_news_lg", disable=['parser', 'ner'])

    try:
        artifacts['xgb'] = joblib.load('xgboost_model_optuna.pkl')
        artifacts['encoder'] = joblib.load('geo_encoder_optuna.pkl')
        artifacts['als'] = joblib.load('als_model.pkl') 
        artifacts['svd'] = joblib.load('svd_model.pkl')
        
        if DATA_SOURCE == 'WEB_APP':
             try:
                 artifacts['vectorizer'] = joblib.load('tfidf_vectorizer.pkl')
             except FileNotFoundError:
                 print("WARNING: 'tfidf_vectorizer.pkl' not found. Text processing for WebApp will fail!")

        try:
            artifacts['pop_map'] = joblib.load('event_pop_map.pkl')
            artifacts['social_map'] = joblib.load('user_social_map.pkl')
        except:
            artifacts['pop_map'] = None
            artifacts['social_map'] = None

    except FileNotFoundError as e:
        print(f"CRITICAL ERROR loading models: {e}") 

    
    if DATA_SOURCE == 'WEB_APP':
        _, df_events = data_loader.load_webapp_raw()
        df_users = data_loader.load_users_webapp()
        df_friends, df_attendees = data_loader.load_social_webapp()
    else:
        _, df_events = data_loader.load_kaggle_raw()
        df_users = data_loader.load_users()
        df_friends, df_attendees = data_loader.load_social_data()

    static_data['events'] = df_events
    static_data['users'] = df_users
    static_data['friends'] = df_friends
    static_data['attendees'] = df_attendees

    if artifacts['pop_map'] is None:
        pop, social = features.global_stats(None, df_attendees, df_friends)
        artifacts['pop_map'] = pop
        artifacts['social_map'] = social

class PredictionRequest(BaseModel):
    user_id: int
    candidate_event_ids: list[int]
    top_k: int = 10

@app.post("/predict")
def predict(request: PredictionRequest):
    if 'xgb' not in artifacts:
        raise HTTPException(status_code=500, detail="Models not loaded properly")

    df_events = static_data['events']
    valid_candidates = df_events[df_events['event_id'].isin(request.candidate_event_ids)].copy()
    
    if valid_candidates.empty:
        return {"user_id": request.user_id, "recommendations": []}

    pred_df = valid_candidates.copy()
    pred_df['user'] = request.user_id
    pred_df['timestamp'] = datetime.utcnow()

    pred_df['time_delta_hours'] = features.calculate_time_delta(pred_df, df_events)
    
    df_cyclic = features.calculate_cyclical_time(valid_candidates)
    cols_cyclic = [c for c in df_cyclic.columns if c != 'event_id']
    pred_df = pred_df.merge(df_cyclic[['event_id'] + cols_cyclic], on='event_id', how='left')

    if DATA_SOURCE == 'WEB_APP':
        if 'vectorizer' not in artifacts:
             raise HTTPException(status_code=500, detail="Vectorizer missing")
        
        clean_texts = preprocess_text_spacy(valid_candidates['description'])
        tfidf_matrix = artifacts['vectorizer'].transform(clean_texts)
        svd_matrix = artifacts['svd'].transform(tfidf_matrix)
        
        svd_cols = [f'svd_{i}' for i in range(svd_matrix.shape[1])]
        svd_df = pd.DataFrame(svd_matrix, columns=svd_cols)
        svd_df['event_id'] = valid_candidates['event_id'].values
        pred_df = pred_df.merge(svd_df, on='event_id', how='left')
    else:
        tfidf_subset = features.get_tfidf_features_from_counts(valid_candidates)
        svd_subset = features.get_svd_features(tfidf_subset, pretrained_model=artifacts['svd'])
        pred_df = pred_df.merge(svd_subset, on='event_id', how='left')

    pred_df['h3_hex'] = features.add_h3_hex(pred_df, df_events)
    try:
        pred_df['geo_ctr_score'] = artifacts['encoder'].transform(pred_df['h3_hex'])
    except:
        pred_df['geo_ctr_score'] = 0.0
    
    pred_df['dist_proxy'] = -1 

    user_row = static_data['users'][static_data['users']['user'] == request.user_id]
    if not user_row.empty:
        pred_df['birthyear'] = user_row.iloc[0]['birthyear']
        pred_df['user_gender'] = user_row.iloc[0]['gender']
        current_year = datetime.now().year
        pred_df['user_age'] = current_year - pred_df['birthyear']
        pred_df['user_gender'] = pred_df['user_gender'].astype('category').cat.codes
    else:
        pred_df['user_age'] = 0
        pred_df['user_gender'] = -1

    f_count, f_ratio = features.calculate_friends_going(
        pred_df, static_data['friends'], static_data['attendees']
    )
    pred_df['friends_going_count'] = f_count
    pred_df['friends_going_ratio'] = f_ratio
    
    pred_df['event_popularity'] = pred_df['event_id'].map(artifacts['pop_map']).fillna(0)
    pred_df['user_total_friends'] = pred_df['user'].map(artifacts['social_map']).fillna(0)

    als_artifacts = artifacts['als']
    als_model = als_artifacts['model']
    user_map = als_artifacts['user_map']
    event_map = als_artifacts['event_map']
    
    def get_als_score_single(row):
        u, e = row['user'], row['event_id']
        if u in user_map and e in event_map:
            u_vec = als_model.user_factors[user_map[u]]
            e_vec = als_model.item_factors[event_map[e]]
            return float(np.dot(u_vec, e_vec))
        return 0.0

    pred_df['als_score'] = pred_df.apply(get_als_score_single, axis=1)
    pred_df['content_score'] = 0.0

    xgb_model = artifacts['xgb']
    booster = xgb_model.get_booster()
    model_cols = booster.feature_names
    
    for col in model_cols:
        if col not in pred_df.columns:
            pred_df[col] = 0
            
    X_pred = pred_df[model_cols]
    
    probs = xgb_model.predict_proba(X_pred)[:, 1]
    
    results = []
    for eid, prob in zip(pred_df['event_id'], probs):
        results.append({"event_id": int(eid), "score": float(prob)})
    
    results = sorted(results, key=lambda x: x['score'], reverse=True)[:request.top_k]

    return {
        "user_id": request.user_id,
        "recommendations": results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)