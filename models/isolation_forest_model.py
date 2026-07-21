from sklearn.ensemble import IsolationForest

try:
    from config import ISOLATION_FOREST_CONTAMINATION, RANDOM_SEED
except ModuleNotFoundError:
    ISOLATION_FOREST_CONTAMINATION = 0.01
    RANDOM_SEED = 42


def train_isolation_forest(feature_matrix):
    model = IsolationForest(
        contamination=ISOLATION_FOREST_CONTAMINATION,
        random_state=RANDOM_SEED,
    )
    model.fit(feature_matrix)
    return model


def score_transactions(model, feature_matrix):
    raw_scores = model.decision_function(feature_matrix)
    inverted_scores = -raw_scores
    return inverted_scores
