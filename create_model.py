import joblib
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine

#DATA_SOURCE = 'WEB_APP'
DATA_SOURCE = 'KAGGLE'
MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.95
DB_CONNECTION_STR = 'postgresql+psycopg2://postgres:piwo@localhost:5433/postgres'

KAGGLE_EVENTS_PATH = 'Data/events.csv'
KAGGLE_TRAIN_PATH = 'Data/train.csv'

def load_and_process_webapp():
    import spacy

    nlp = spacy.load("pl_core_news_lg", disable=['parser', 'ner'])
    db_connection = create_engine(DB_CONNECTION_STR)

    query = """
    SELECT
        "Id" AS event_id,
        "Info_Title" || ' ' || "Info_Title" || ' ' || "Info_Description" AS description
    FROM "Events"
    WHERE "Info_Description" IS NOT NULL
    """

    df = pd.read_sql(query, db_connection)

    #tworzenie tokenow
    def preprocess_text(texts):
        clean_texts = []
        for desc in nlp.pipe(texts,batch_size=100,n_process=1):
            tokens = []
            for token in desc:
                if not token.is_stop and not token.is_punct and token.is_alpha:
                    if token.pos_ == "PROPN":
                        tokens.append(token.lemma_)
                    else:
                        tokens.append(token.lemma_.lower())
            clean_texts.append(" ".join(tokens))
        return clean_texts

    df['processed_text'] = preprocess_text(df['description'].astype(str))

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(df['processed_text'])
    return tfidf_matrix,df['event_id']


def load_and_process_kaggle():

    df_train = pd.read_csv(KAGGLE_TRAIN_PATH)
    feature_cols = [f'c_{i}' for i in range(1, 101)]  # count_1 do count_100 bez other
    cols_to_load = ['event_id'] + feature_cols

    df_events = pd.read_csv(KAGGLE_EVENTS_PATH, usecols=cols_to_load)
    df_events = df_events.sort_values('event_id').reset_index(drop=True)

    # zamiana na wagi TF-IDF.
    counts_matrix = csr_matrix(df_events[feature_cols].values)

    tfidf_matrix = TfidfTransformer().fit_transform(counts_matrix)

    tfidf_df = pd.DataFrame(tfidf_matrix, columns=[f'tfidf_{i}' for i in range(1, 101)])
    tfidf_df['event_id'] = df_events['event_id']

    df_final = df_train.merge(tfidf_df, on='event_id',how='left')

    input_features = ['time_delta_hours']+[f'tfidf_{i}' for i in range(1, 101)]
    x = df_final[input_features]
    y = df_final['interested']
    return x,y

if __name__ == "__main__":
    if DATA_SOURCE == 'WEB_APP':
        matrix, event_ids = load_and_process_webapp()
    elif DATA_SOURCE == 'KAGGLE':
        matrix, event_ids = load_and_process_kaggle()
    else:
        raise ValueError("Nieznany DATA_SOURCE")

model_data = {
        'tfidf_matrix': matrix,
        'indices': pd.Series(range(len(event_ids)), index=event_ids),
        'event_ids_map': {idx: eid for idx, eid in enumerate(event_ids)}
    }
joblib.dump(model_data, 'recommendation_model.pkl')

def calculate_time_delta(df_interactions,df_events):
    df_interactions['timestamp'] = pd.to_datetime(df_interactions['timestamp'],utc=True,errors="coerce")
    df_events['start_time'] = pd.to_datetime(df_events['start_time'],utc=True,errors="coerce")

    merged = df_interactions.merge(df_events[['event_id','start_time']], on='event_id', how='left')
    time_diff = merged['start_time'] - merged['timestamp']
    merged['time_delta_hours'] = time_diff.dt.total_seconds()/3600

    return merged['time_delta_hours']
