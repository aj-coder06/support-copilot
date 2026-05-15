import json
from datetime import datetime


class FeedbackLogger:
    def __init__(self, file_path="logs/feedback.json"):
        self.file_path = file_path

    def save_feedback(self, query, answer, feedback):
        entry = {
            "query": query,
            "answer": answer,
            "feedback": feedback,
            "timestamp": str(datetime.now())
        }

        try:
            with open(self.file_path, "r") as f:
                data = json.load(f)
        except:
            data = []

        data.append(entry)

        with open(self.file_path, "w") as f:
            json.dump(data, f, indent=2)