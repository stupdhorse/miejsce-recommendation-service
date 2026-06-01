import pandas as pd
from sqlalchemy import create_engine
import config

def load_kaggle_raw():
    df_train = pd.read_csv(config.KAGGLE_TRAIN_PATH)
    if 'event' in df_train.columns:
        df_train = df_train.rename(columns={'event': 'event_id'})

    feature_cols = [f'c_{i}' for i in range(1, 101)]
    cols_to_load = ['event_id', 'start_time', 'lat', 'lng'] + feature_cols
    
    df_events = pd.read_csv(config.KAGGLE_EVENTS_PATH, usecols=cols_to_load)
    
    df_events = df_events.sort_values('event_id').reset_index(drop=True)

    return df_train, df_events


def load_users():
    df_users = pd.read_csv(config.KAGGLE_USERS_PATH)
    return df_users


def load_social_data():
    df_friends = pd.read_csv(config.KAGGLE_FRIENDS_PATH)
    df_attendees = pd.read_csv(config.KAGGLE_ATTENDEES_PATH)

    if 'event' in df_attendees.columns:
        df_attendees = df_attendees.rename(columns={'event': 'event_id'})
        
    return df_friends, df_attendees


def load_kaggle_test():
    df_test = pd.read_csv(config.KAGGLE_TEST_PATH)

    if 'event' in df_test.columns:
        df_test = df_test.rename(columns={'event': 'event_id'})

    return df_test

def load_webapp_raw():

    db_connection = create_engine(config.DB_CONNECTION_STR)

    query = """
    SELECT
        "Id" AS event_id,
        "Info_Title" || ' ' || COALESCE("Info_Description", '') AS description,
        "Info_StartTime" AS start_time,
        "Info_Latitude" AS lat,
        "Info_Longitude" AS lng
    FROM "Events"
    WHERE "IsDeleted" = False
    """
    df_events = pd.read_sql(query, db_connection)
    
    return pd.DataFrame(), df_events


def load_users_webapp():
    db_connection = create_engine(config.DB_CONNECTION_STR)

    query = """
    SELECT 
        "Id" AS user,
        "BasicInfo_Gender" AS gender,
        CAST(EXTRACT(YEAR FROM "BasicInfo_DateOfBirth") AS INTEGER) AS birthyear
    FROM "UserProfiles"
    """
    return pd.read_sql(query, db_connection)


def load_social_webapp():
    print("--- [WebApp] Loading Social Data from DB ---")
    db_connection = create_engine(config.DB_CONNECTION_STR)

    query_friends = """
    SELECT 
        "FriendOfId" AS user,
        STRING_AGG("FriendsId"::text, ' ') AS friends
    FROM "UserProfileFriends"
    GROUP BY "FriendOfId"
    """
    df_friends = pd.read_sql(query_friends, db_connection)

    query_attendees = """
    SELECT 
        "EventId" AS event_id,
        STRING_AGG("UserId"::text, ' ') AS yes,
        '' AS maybe,
        '' AS invited,
        '' AS no
    FROM "UserInterests"
    WHERE "IsInterested" = True
    GROUP BY "EventId"
    """
    df_attendees = pd.read_sql(query_attendees, db_connection)
    
    return df_friends, df_attendees