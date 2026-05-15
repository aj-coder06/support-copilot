import json
from datetime import datetime


class Logger:
    def __init__(self, file_path="logs/interactions.json"):
        self.file_path = file_path

    def log(self, data):
        data["timestamp"] = str(datetime.now())

        try:
            with open(self.file_path, "r") as f:
                logs = json.load(f)
        except:
            logs = []

        logs.append(data)

        with open(self.file_path, "w") as f:
            json.dump(logs, f, indent=2)