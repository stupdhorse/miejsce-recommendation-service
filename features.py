# features.py
from datetime import datetime
import gc

import h3
import implicit
import numpy as np
import pandas as pd
import spacy
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
import config


def calculate_time_delta(df_interactions, df_events):
    interactions = df_interactions.copy()
    events = df_events.copy()

    interactions['timestamp'] = pd.to_datetime(interactions['timestamp'], utc=True, errors="coerce")
    events['start_time'] = pd.to_datetime(events['start_time'], utc=True, errors="coerce")

    merged = interactions.merge(events[['event_id', 'start_time']], on='event_id', how='left')
    time_diff = (merged['start_time'] - merged['timestamp']).dt.total_seconds()/3600

    time_diff = time_diff.fillna(0)

    return np.sign(time_diff) * np.log1p(np.abs(time_diff))

def calculate_cyclical_time(df_events):
    events = df_events.copy()
    events['start_time'] = pd.to_datetime(events['start_time'],utc=True,errors="coerce")

    events['hour'] = events['start_time'].dt.hour
    events['hour_sin'] = np.sin(2*np.pi*events['hour']/24.0)
    events['hour_cos'] = np.cos(2*np.pi*events['hour']/24.0)

    events['dayofweek']=events['start_time'].dt.dayofweek
    events['day_sin'] = np.sin(2*np.pi*events['dayofweek']/7.0)
    events['day_cos'] = np.cos(2*np.pi*events['dayofweek']/7.0)

    events['month']=events['start_time'].dt.month
    events['month_sin'] = np.sin(2*np.pi*(events['month']-1)/12.0)
    events['month_cos'] = np.cos(2*np.pi*(events['month']-1)/12.0)

    events['is_weekend'] = (events['dayofweek']>=5).astype(int)

    return events[['event_id', 'hour','hour_sin','hour_cos', 'dayofweek','day_sin', 'day_cos','month','month_cos', 'month_sin','is_weekend']]

def get_tfidf_features_from_counts(df_events):
    feature_cols = [f'c_{i}' for i in range(1, 101)]

    counts_matrix = csr_matrix(df_events[feature_cols].values)
    tfidf_transformer = TfidfTransformer()
    tfidf_matrix = tfidf_transformer.fit_transform(counts_matrix)

    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f'tfidf_{i}' for i in range(1, 101)]
    )
    tfidf_df['event_id'] = df_events['event_id']
    return tfidf_df

def calculate_friends_going(df_interactions, df_friends, df_ateendees):
    friends_lookup = dict(zip(
        df_friends['user'],
        df_friends['friends'].fillna("").apply(lambda x: set(x.split()))
    ))

    attendees_yes_lookup = dict(zip(
        df_ateendees['event_id'],
        df_ateendees['yes'].fillna("").apply(lambda x: set(x.split()))
    ))

    attendees_maybe_lookup = dict(zip(
        df_ateendees['event_id'],
        df_ateendees['maybe'].fillna("").apply(lambda x: set(x.split()))
    ))

    social_scores = []
    social_ratios = []

    for user, event in zip(df_interactions['user'], df_interactions['event_id']):
        user_friends = friends_lookup.get(user, set())
        total_friends_count = len(user_friends)

        if total_friends_count == 0:
            social_scores.append(0.0)
            social_ratios.append(0.0)
            continue

        set_yes = attendees_yes_lookup.get(event, set())
        set_maybe = attendees_maybe_lookup.get(event, set())

        friends_yes = user_friends.intersection(set_yes)
        count_yes = len(friends_yes)

        friends_maybe = user_friends.intersection(set_maybe) - friends_yes
        count_maybe = len(friends_maybe)

        current_score = count_yes * 1.0 + count_maybe * 0.5
        current_ratio = current_score / total_friends_count

        social_scores.append(current_score)
        social_ratios.append(current_ratio)

    return social_scores, social_ratios

def global_stats(df_train,df_attendees,df_friends):
    event_popularity = df_attendees.set_index('event_id').apply(
        lambda row: len(str(row['yes']).split()) + len(str(row['maybe']).split()), axis=1
    ).to_dict()
    user_social_capital = dict(zip(
        df_friends['user'],
        df_friends['friends'].fillna("").apply(lambda x: len(x.split()))
    ))
    return event_popularity, user_social_capital

def calculate_content_affinity(df_target, df_source_train, df_events, n_components=30):
    c_cols = [col for col in df_events.columns if col.startswith('tfidf_')]
    if not c_cols:
        return np.zeros(len(df_target))

    unique_events = df_events.drop_duplicates(subset='event_id').set_index('event_id')

    tfidf_matrix = unique_events[c_cols].values.astype(np.float32)

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    svd_matrix = svd.fit_transform(tfidf_matrix)

    # Normalizacja (żeby dot product był kosinusowy: -1 do 1)
    svd_matrix = normalize(svd_matrix, axis=1, norm='l2')

    # Mapa: event_id -> wektor SVD
    event_to_vec = dict(zip(unique_events.index, svd_matrix))

    # Bierzemy pozytywy z treningu
    train_positives = df_source_train[df_source_train.get('interested', 0) == 1]

    user_profiles = {}

    # Grupowanie user -> lista event_id
    user_history = train_positives.groupby('user')['event_id'].apply(list)

    for user, history_eids in user_history.items():
        vectors = []
        for eid in history_eids:
            if eid in event_to_vec:
                vectors.append(event_to_vec[eid])

        if vectors:
            # Średni wektor usera
            avg_vec = np.mean(vectors, axis=0)
            # Renormalizacja
            avg_vec = avg_vec / (np.linalg.norm(avg_vec) + 1e-9)
            user_profiles[user] = avg_vec

    scores = []

    target_users = df_target['user'].values
    target_events = df_target['event_id'].values

    default_vec = np.zeros(n_components, dtype=np.float32)

    u_matrix = np.array([user_profiles.get(u, default_vec) for u in target_users])
    e_matrix = np.array([event_to_vec.get(e, default_vec) for e in target_events])

    scores = np.sum(u_matrix * e_matrix, axis=1)

    gc.collect()
    return scores


def get_svd_features(df_tfidf, n_components=30, return_model=False, pretrained_model=None):
    tfidf_cols = [c for c in df_tfidf.columns if 'tfidf_' in c]

    if pretrained_model is not None:
        svd = pretrained_model
        matrix = svd.transform(df_tfidf[tfidf_cols].fillna(0))
    else:
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        matrix = svd.fit_transform(df_tfidf[tfidf_cols].fillna(0))

    svd_cols = [f'svd_{i}' for i in range(n_components)]
    svd_df = pd.DataFrame(matrix, columns=svd_cols)
    svd_df['event_id'] = df_tfidf['event_id'].values

    if return_model:
        return svd_df, svd
    return svd_df

def calculate_als_features_split(df_target, df_model_source, df_attendees, factors=128, iterations=30,
                                 pretrained_model=None):
    import implicit
    from scipy.sparse import csr_matrix
    import numpy as np

    if pretrained_model is None:

        WEIGHT_GOING = 4.0
        WEIGHT_MAYBE = 2.0
        WEIGHT_INTERESTED = 1.0
        interaction_map = {}

        all_users = set()
        all_events = set()
        if df_attendees is not None:
            for _, row in df_attendees.iterrows():
                eid = row['event_id']

                yes_str = str(row.get('yes', ''))
                for uid in yes_str.split():
                    if uid and uid.isdigit():
                        uid = int(uid)
                        all_users.add(uid)
                        all_events.add(eid)
                        current_w = interaction_map.get((uid, eid), 0.0)
                        interaction_map[(uid, eid)] = max(current_w, WEIGHT_GOING)

                maybe_str = str(row.get('maybe', ''))
                for uid in maybe_str.split():
                    if uid and uid.isdigit():
                        uid = int(uid)
                        all_users.add(uid)
                        all_events.add(eid)
                        current_w = interaction_map.get((uid, eid), 0.0)
                        interaction_map[(uid, eid)] = max(current_w, WEIGHT_MAYBE)

        if df_model_source is not None:
            train_positives = df_model_source[df_model_source.get('interested', 0) == 1]

            for _, row in train_positives.iterrows():
                uid = int(row['user'])
                eid = row['event_id']
                all_users.add(uid)
                all_events.add(eid)

                current_w = interaction_map.get((uid, eid), 0.0)
                interaction_map[(uid, eid)] = max(current_w, WEIGHT_INTERESTED)

        user_to_idx = {u: i for i, u in enumerate(all_users)}
        event_to_idx = {e: i for i, e in enumerate(all_events)}

        rows = []
        cols = []
        data = []

        for (uid, eid), weight in interaction_map.items():
            rows.append(user_to_idx[uid])
            cols.append(event_to_idx[eid])
            data.append(weight)

        matrix_user_item = csr_matrix((data, (rows, cols)), shape=(len(all_users), len(all_events)))

        model = implicit.als.AlternatingLeastSquares(
            factors=factors,
            iterations=iterations,
            regularization=0.05,
            alpha=40,
            random_state=42
        )
        model.fit(matrix_user_item)

        model_artifacts = {
            'model': model,
            'user_map': user_to_idx,
            'event_map': event_to_idx
        }

    else:
        model_artifacts = pretrained_model

    model = model_artifacts['model']
    user_to_idx = model_artifacts['user_map']
    event_to_idx = model_artifacts['event_map']

    def get_score(row):
        u = row['user']
        e = row['event_id']

        if u in user_to_idx and e in event_to_idx:
            u_idx = user_to_idx[u]
            e_idx = event_to_idx[e]

            u_vec = model.user_factors[u_idx]
            e_vec = model.item_factors[e_idx]

            return np.dot(u_vec, e_vec)

        return -1

    scores = df_target.apply(get_score, axis=1)

    non_zeros = scores[scores != 0].count()
    scores = scores.values.astype(np.float32)

    scores = (scores - scores.mean()) / (scores.std() + 1e-9)

    scores = np.clip(scores, -5, 5)

    return scores, model_artifacts

def add_user_age(df_train, df_users):
    reference_date = datetime.utcnow()
    user_birthyear = df_users.set_index('user_id')['birthyear'].to_dict()
    df_train['user_age'] = df_train['user'].apply(lambda x: reference_date.year - int(user_birthyear[x])
                                                 if x in user_birthyear and pd.notnull(user_birthyear[x]) else None)
    return df_train

def add_user_gender(df_train, df_users):
    user_gender = df_users.set_index('user_id')['gender'].to_dict()
    df_train['user_gender'] = df_train['user'].apply(lambda x: user_gender.get(x,None))
    return df_train


def get_user_median_coords(df_history, df_events):

    event_coords = df_events[['event_id', 'lat', 'lng']]

    merged = df_history[['user', 'event_id']].merge(event_coords, on='event_id', how='inner')

    user_medians = merged.groupby('user')[['lat', 'lng']].median()

    user_medians = user_medians.rename(columns={'lat': 'user_med_lat', 'lng': 'user_med_lng'})

    return user_medians


def calculate_distance_from_proxy(df_target, df_user_medians, df_events):

    event_locs = df_events[['event_id', 'lat', 'lng']].rename(columns={'lat': 'e_lat', 'lng': 'e_lng'})

    merged = df_target.merge(df_user_medians, left_on='user', right_index=True, how='left')
    merged = merged.merge(event_locs, on='event_id', how='left')

    def haversine(lon1, lat1, lon2, lat2):
        lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2

        a = np.clip(a, 0, 1)

        c = 2 * np.arcsin(np.sqrt(a))
        km = 6367 * c
        return km

    dist = haversine(
        merged['user_med_lng'], merged['user_med_lat'],
        merged['e_lng'], merged['e_lat']
    )

    dist = dist.fillna(-1)
    return dist.apply(lambda x: np.log1p(x) if x >= 0 else -1)

def add_h3_hex(df_train,df_events,resolution=5):
    merged = df_train.merge(df_events[['event_id','lat','lng']],on='event_id',how='left')
    def get_hex(row):
        if pd.notnull(row['lat']) and pd.notnull(row['lng']):
            return h3.latlng_to_cell(row['lat'],row['lng'],resolution)
        else:
            return "MISSING_GEO"
    return merged.apply(get_hex, axis=1)

def process_text_spacy(df):
    nlp = spacy.load("pl_core_news_lg", disable=['parser', 'ner'])

    clean_texts = []
    for desc in nlp.pipe(df['description'].astype(str), batch_size=100, n_process=1):
        tokens = [t.lemma_.lower() if t.pos_ != "PROPN" else t.lemma_
                  for t in desc if not t.is_stop and not t.is_punct and t.is_alpha]
        clean_texts.append(" ".join(tokens))

    return clean_texts


def get_tfidf_webapp(texts):
    vectorizer = TfidfVectorizer(
        max_features=config.MAX_FEATURES,
        min_df=config.MIN_DF,
        max_df=config.MAX_DF,
        ngram_range=(1, 2)
    )
    return vectorizer.fit_transform(texts)