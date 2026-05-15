from src.utils.logger import Logger
from src.utils.feedback import FeedbackLogger


class SupportRouter:
    def __init__(self, rag_pipeline, intent_classifier):
        self.rag = rag_pipeline
        self.clf = intent_classifier
        self.feedback_logger = FeedbackLogger()
        self.logger = Logger()

    def submit_feedback(self, query, answer, feedback):
        self.feedback_logger.save_feedback(query, answer, feedback)

    def handle_query(self, query):
        intent, confidence = self.clf.predict(query)

        answer = self.rag.generate_response(query)

        if confidence < 0.7 or len(answer.strip()) == 0:
            result = {
                "query": query,
                "intent": str(intent),
                "confidence": float(confidence),
                "action": "escalate",
                "message": "Escalated to human support"
            }
        else:
            result = {
                "query": query,
                "intent": str(intent),
                "confidence": float(confidence),
                "action": "resolve",
                "answer": answer
            }

        # Log interaction
        self.logger.log(result)

        return result