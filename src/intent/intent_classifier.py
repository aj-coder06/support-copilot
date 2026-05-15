from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class IntentClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.model = LogisticRegression()

        # Rule-based keywords (strong signals)
        self.keyword_map = {
            "billing": ["refund", "payment", "charged", "bill"],
            "technical": ["crash", "bug", "error", "not working"],
            "account": ["login", "password", "account"],
            "general": ["support", "contact", "help"]
        }

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def rule_based_intent(self, text):
        text = text.lower()

        for intent, keywords in self.keyword_map.items():
            if any(word in text for word in keywords):
                return intent, 0.9  # high confidence

        return None, 0

    def predict(self, text):
        # Step 1: Rule-based check
        intent, confidence = self.rule_based_intent(text)
        if intent:
            return intent, confidence

        # Step 2: ML fallback
        X = self.vectorizer.transform([text])
        pred = self.model.predict(X)[0]
        prob = max(self.model.predict_proba(X)[0])

        return pred, prob