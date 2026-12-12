import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from crypto_regime_copilot.features.model import BASE_FEATURES


# Every numeric market feature. is_eth is left out: it names the asset, it does not describe the market.
STRUCTURE_FEATURES = [feature for feature in BASE_FEATURES if feature != "is_eth"]

# PC1 (trend) and PC2 (volatility) hold about half of the train variance and are
# the two components with a clear meaning. KMeans finds nearly the same two
# states on five components.
N_COMPONENTS = 2

# Two states have the best silhouette; three nearly tie, so the simplest one stays.
N_STATES = 2


def fit_pca(train: pd.DataFrame, features: list[str] = STRUCTURE_FEATURES) -> tuple[pd.Series, pd.DataFrame]:
    """
    Fit a PCA on the standardized train features.

    Args:
        train: Train rows with the feature columns.
        features: Columns to decompose.

    Returns:
        Share of the variance explained by each component, and the loadings
        of each feature (rows) on each component (columns PC1, ...).
    """
    pca = PCA().fit(StandardScaler().fit_transform(train[features]))
    names = [f"PC{index + 1}" for index in range(pca.n_components_)]

    explained = pd.Series(pca.explained_variance_ratio_, index=names)
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=names)

    return explained, loadings


def fit_projection(train: pd.DataFrame, n_components: int = N_COMPONENTS) -> Pipeline:
    """
    Fit the projection of the features onto the main components.

    Args:
        train: Train rows with the columns of STRUCTURE_FEATURES.
        n_components: Number of components to keep.

    Returns:
        Fitted pipeline that standardizes the features and projects them.
    """
    return make_pipeline(StandardScaler(), PCA(n_components)).fit(train[STRUCTURE_FEATURES])


def compare_state_counts(train: pd.DataFrame, counts: range = range(2, 9)) -> pd.Series:
    """
    Compare numbers of KMeans states on the component space.

    Args:
        train: Train rows with the columns of STRUCTURE_FEATURES.
        counts: Numbers of states to try.

    Returns:
        Silhouette of each number of states: 1 for well separated groups, 0
        for groups that touch each other.
    """
    points = fit_projection(train).transform(train[STRUCTURE_FEATURES])
    silhouettes = {
        count: silhouette_score(points, KMeans(n_clusters=count, n_init=10, random_state=42).fit_predict(points))
        for count in counts
    }

    return pd.Series(silhouettes, name="silhouette")


def fit_states(train: pd.DataFrame, n_states: int = N_STATES) -> tuple[Pipeline, KMeans]:
    """
    Group the train days into market states: KMeans on the main components.

    Args:
        train: Train rows with the columns of STRUCTURE_FEATURES.
        n_states: Number of clusters.

    Returns:
        The projection and the KMeans fitted on the train, to assign states
        to any other row.
    """
    projection = fit_projection(train)
    points = projection.transform(train[STRUCTURE_FEATURES])

    return projection, KMeans(n_clusters=n_states, n_init=10, random_state=42).fit(points)


def assign_states(projection: Pipeline, kmeans: KMeans, data: pd.DataFrame) -> pd.Series:
    """
    Assign each row to its nearest state.

    Args:
        projection: Projection from fit_states.
        kmeans: KMeans from fit_states.
        data: Rows with the columns of STRUCTURE_FEATURES.

    Returns:
        State number of each row, with the index of data.
    """
    return pd.Series(kmeans.predict(projection.transform(data[STRUCTURE_FEATURES])), index=data.index)


def transition_matrix(data: pd.DataFrame, states: pd.Series, n_states: int = N_STATES) -> np.ndarray:
    """
    Estimate the day-to-day transition probabilities between states.

    Moves are counted inside each asset only, so the last day of one asset
    never counts as moving into the first day of the other.

    Args:
        data: Rows with the columns asset and date.
        states: State of each row, from assign_states.
        n_states: Number of states.

    Returns:
        Matrix whose row i holds the probabilities of moving from state i
        today to each state tomorrow; every row sums to 1.
    """
    counts = np.zeros((n_states, n_states))
    for _, rows in data.assign(state=states).sort_values("date").groupby("asset"):
        sequence = rows["state"].to_numpy()
        np.add.at(counts, (sequence[:-1], sequence[1:]), 1)

    return counts / counts.sum(axis=1, keepdims=True)
