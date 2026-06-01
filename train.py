import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
# import optuna  # <--- Optuna nie jest już potrzebna do importu, jeśli jej nie używamy
import category_encoders as ce
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score, average_precision_score

import config
import data_loader
import features


def run_kaggle_pipeline():
    # -------------------------------------------------------------------------
    # 1. WCZYTANIE DANYCH
    # -------------------------------------------------------------------------
    print("--- 1. Wczytywanie danych surowych ---")
    df_raw, df_events = data_loader.load_kaggle_raw()
    df_friends, df_attendees = data_loader.load_social_data()
    df_users = data_loader.load_users()

    # -------------------------------------------------------------------------
    # 2. CECHY STATELESS (Bezpieczne, liczymy raz na początku)
    # -------------------------------------------------------------------------
    print("--- 2. Feature Engineering (Stateless) ---")
    df_raw['time_delta_hours'] = features.calculate_time_delta(df_raw, df_events)
    user_medians = features.get_user_median_coords(df_raw, df_events)

    df_cyclic = features.calculate_cyclical_time(df_events)
    tfidf_df = features.get_tfidf_features_from_counts(df_events)

    svd_df, svd_model = features.get_svd_features(tfidf_df, n_components=40, return_model=True)

    df_full = df_raw.merge(tfidf_df, on='event_id', how='left')
    df_full = df_full.merge(df_cyclic, on='event_id', how='left')
    df_full['h3_hex'] = features.add_h3_hex(df_full, df_events)
    df_full['dist_proxy'] = features.calculate_distance_from_proxy(df_full, user_medians, df_events)

    df_full = df_full.merge(svd_df, on='event_id', how='left')

    friends_going_count, friends_going_ratio = features.calculate_friends_going(df_full, df_friends, df_attendees)
    df_full['friends_going_count'] = friends_going_count
    df_full['friends_going_ratio'] = friends_going_ratio

    pop_map, social_map = features.global_stats(df_full, df_attendees, df_friends)
    df_full['event_popularity'] = df_full['event_id'].map(pop_map).fillna(0)
    df_full['user_total_friends'] = df_full['user'].map(social_map).fillna(0)

    df_full = features.add_user_age(df_full, df_users)
    df_full = features.add_user_gender(df_full, df_users)
    df_full['user_gender'] = df_full['user_gender'].astype('category').cat.codes

    # -------------------------------------------------------------------------
    # 3. PODZIAŁ GLOBALNY TRAIN / TEST
    # -------------------------------------------------------------------------
    print("\n--- 3. Podział na Train / Test (Split 80/20) ---")
    X = df_full
    y = df_full['interested']

    X_train_global, X_test_global, y_train_global, y_test_global = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Definiowanie kolumn cech (używane w Finalnym modelu)
    cyclic_cols = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos']
    time_cols = ['hour', 'day', 'month', 'is_weekend']
    tfidf_cols = [c for c in X_train_global.columns if 'tfidf_' in c]
    svd_cols = [c for c in X_train_global.columns if 'svd_' in c]

    feature_cols = [
                       'time_delta_hours',
                       'time_cols',
                       'friends_going_ratio',
                       'friends_going_count',
                       'event_popularity',
                       'user_total_friends',
                       'user_age',
                       'user_gender',
                       'dist_proxy',
                       'geo_ctr_score',  # Ta cecha powstanie później (dynamicznie)
                       'als_score',  # Ta cecha powstanie później (dynamicznie)
                       'content_score'  # Ta cecha powstanie później (dynamicznie)
                   ] + cyclic_cols + svd_cols

    print("\n--- 4. Optuna: SKIPPED (Używanie parametrów manualnych) ---")

    # --- ZMIANA: Zamiast Optuny, definiujemy parametry ręcznie ---
    best_params = {
        'learning_rate': 0.04923116501011592,
        'max_depth': 5,
        'subsample': 0.8778404936352349,
        'colsample_bytree': 0.5956605679391181,
        'min_child_weight': 3,
        'gamma': 2.8242931249510486,
        'scale_pos_weight': 2.894422590339661
    }

    print(f"Manual Params: {best_params}")

    # -------------------------------------------------------------------------
    # 5. Feature Engineering (Final Model na pełnym Train)
    # -------------------------------------------------------------------------
    print("\n--- 5. Feature Engineering (Final Model na pełnym Train) ---")

    X_train_final = X_train_global.copy()
    X_test_final = X_test_global.copy()

    # A. Target Encoding
    print("   -> Target Encoding...")
    final_encoder = ce.TargetEncoder(cols=['h3_hex'], smoothing=10)
    X_train_final['geo_ctr_score'] = final_encoder.fit_transform(X_train_final['h3_hex'], y_train_global)
    X_test_final['geo_ctr_score'] = final_encoder.transform(X_test_final['h3_hex'])

    # B. ALS (Pełne parametry dla modelu finalnego)
    print("   -> Generowanie ALS (Full params)...")
    train_als_scores, als_model = features.calculate_als_features_split(
        df_target=X_train_final,
        df_model_source=X_train_final,
        df_attendees=df_attendees,
        factors=128, iterations=200
    )
    X_train_final['als_score'] = train_als_scores

    test_als_scores, _ = features.calculate_als_features_split(
        df_target=X_test_final,
        df_model_source=None,
        df_attendees=None,
        pretrained_model=als_model
    )
    X_test_final['als_score'] = test_als_scores

    # C. Content Affinity
    print("   -> Generowanie Content Affinity...")
    X_train_final['content_score'] = features.calculate_content_affinity(
        df_target=X_train_final, df_source_train=X_train_final, df_events=df_events
    )
    X_test_final['content_score'] = features.calculate_content_affinity(
        df_target=X_test_final, df_source_train=X_train_final, df_events=df_events
    )

    # -------------------------------------------------------------------------
    # 6. TRENING MODELU (Manual Params)
    # -------------------------------------------------------------------------
    print("\n--- 6. Trening XGBoost (Manual Params) ---")

    # Składamy ostateczne parametry: Te manualne + wymagane techniczne
    final_params = best_params.copy()  # <--- ZMIANA: używamy best_params zamiast study.best_params
    final_params.update({
        'objective': 'binary:logistic',
        'tree_method': 'hist',
        'eval_metric': 'auc',
        'n_estimators': 1500  # Zwiększamy dla ostatecznego treningu
    })

    final_model = xgb.XGBClassifier(**final_params, early_stopping_rounds=100)

    # Upewniamy się, że kolumny są w tej samej kolejności
    train_cols = [c for c in feature_cols if c in X_train_final.columns]

    # Używamy X_test_final jako zbioru walidacyjnego dla early stopping
    final_model.fit(
        X_train_final[train_cols], y_train_global,
        eval_set=[(X_test_final[train_cols], y_test_global)],
        verbose=100
    )

    # -------------------------------------------------------------------------
    # 7. EWALUACJA
    # -------------------------------------------------------------------------
    print("\n--- 7. Ewaluacja (Active Users Only) ---")

    known_users = set(X_train_final[y_train_global == 1]['user'].unique())
    for _, row in df_attendees.iterrows():
        users_str = str(row['yes']) + " " + str(row['maybe'])
        for uid in users_str.split():
            if uid and uid.isdigit(): known_users.add(int(uid))

    mask_active = X_test_final['user'].isin(known_users)
    X_test_active = X_test_final[mask_active].copy()
    y_test_active = y_test_global[mask_active]

    print(f"Test Set: {len(X_test_global)} -> Active Only: {len(X_test_active)}")

    if len(X_test_active) > 0:
        y_probs = final_model.predict_proba(X_test_active[train_cols])[:, 1]

        # Threshold Tuning - szukamy progu dla najlepszego F1 na finalnym modelu
        best_thr, best_f1 = 0.5, 0
        for thr in np.arange(0.2, 0.8, 0.05):
            f1 = f1_score(y_test_active, (y_probs >= thr).astype(int))
            if f1 > best_f1: best_f1, best_thr = f1, thr

        print(f"   -> Wybrano próg: {best_thr:.2f} (F1: {best_f1:.4f})")
        y_pred = (y_probs >= best_thr).astype(int)

        print(f"ROC AUC:  {roc_auc_score(y_test_active, y_probs):.4f}")
        print(f"Accuracy: {accuracy_score(y_test_active, y_pred):.4f}")

        tn, fp, fn, tp = confusion_matrix(y_test_active, y_pred).ravel()
        print(f"Confusion Matrix:\nTN={tn}, FP={fp}\nFN={fn}, TP={tp}")
        if (tp + fn) > 0:
            print(f"Recall: {tp / (tp + fn):.2%}")
        else:
            print("Recall: N/A (brak TP+FN)")

    # Feature Importance
    feature_imp = pd.DataFrame({
        'feature': train_cols,
        'importance': final_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop 30 Najważniejszych Cech:")
    print(feature_imp.head(30))

    # Zapis
    joblib.dump(final_model, 'xgboost_model_optuna.pkl')
    joblib.dump(final_encoder, 'geo_encoder_optuna.pkl')
    joblib.dump(als_model, 'als_model.pkl')
    joblib.dump(svd_model, 'svd_model.pkl')
    joblib.dump(pop_map, 'event_pop_map.pkl')
    joblib.dump(social_map, 'user_social_map.pkl')


if __name__ == "__main__":
    run_kaggle_pipeline()