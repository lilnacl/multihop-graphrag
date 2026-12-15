from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class Gate:
    """Abstain using lexical coverage and query text before dense retrieval."""

    def design(self, text, features, fit=False):
        sparse = self.cv.fit_transform(text) if fit else self.cv.transform(text)
        arr = features
        numeric = self.scaler.fit_transform(arr) if fit else self.scaler.transform(arr)
        return hstack([sparse * 4, numeric])

    def fit(self, text, features, y):
        self.cv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(alpha=0.5, max_iter=500)
        self.clf.fit(self.design(text, features, True), y)
        return self

    def predict(self, text, features):
        return self.clf.predict_proba(self.design(text, features))[:, 1]
