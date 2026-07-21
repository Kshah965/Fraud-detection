from sklearn.neighbors import LocalOutlierFactor

try:
    from config import LOF_CONTAMINATION, LOF_N_NEIGHBORS
except ModuleNotFoundError:
    LOF_CONTAMINATION = 0.01
    LOF_N_NEIGHBORS = 20


def train_lof(feature_matrix):
    model = LocalOutlierFactor(
        n_neighbors=LOF_N_NEIGHBORS,
        contamination=LOF_CONTAMINATION,
        novelty=True,
    )
    model.fit(feature_matrix)
    return model


def score_transactions(model, feature_matrix):
    raw_scores = model.decision_function(feature_matrix)
    inverted_scores = -raw_scores
    return inverted_scores
