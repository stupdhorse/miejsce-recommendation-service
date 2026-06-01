import os

DATA_SOURCE = 'KAGGLE'
#DATA_SOURCE = 'WEB_APP'

DB_USER = os.getenv('DB_USER', 'postgres')
DB_PASS = os.getenv('DB_PASSWORD', 'piwo')
DB_HOST = os.getenv('DB_HOST', 'localhost')
DB_PORT = os.getenv('DB_PORT', '5433')
DB_NAME = os.getenv('DB_NAME', 'postgres')

DB_CONNECTION_STR = f'postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}'

KAGGLE_EVENTS_PATH = 'Data/events.csv'
KAGGLE_FRIENDS_PATH = 'Data/user_friends.csv'
KAGGLE_ATTENDEES_PATH = 'Data/event_attendees.csv'
KAGGLE_USERS_PATH = 'Data/users.csv'
KAGGLE_TRAIN_PATH = 'Data/train.csv'
KAGGLE_TEST_PATH = 'Data/test.csv'

# Parametry modelu NLP
MAX_FEATURES = 9000
MIN_DF = 2
MAX_DF = 0.95

XGB_PARAMS = {
    'objective': 'binary:logistic',
    'tree_method': 'hist',
    'eval_metric': 'auc',
    'n_jobs': -1,
    'n_estimators': 1500,  # Ustawione sztywno dla finalnego treningu

    # Parametry z Trial 96
    'learning_rate': 0.2583686501973252,
    'max_depth': 8,
    'subsample': 0.7227742282519218,
    'colsample_bytree': 0.5649873229422248,
    'min_child_weight': 9,
    'gamma': 1.7026058622674527,
    'scale_pos_weight': 3.7117848748105127
}