import json

def load_faq(path):
    with open(path, 'r') as f:
        data = json.load(f)
    
    texts = []
    for item in data:
        texts.append(item["question"] + " " + item["answer"])
    
    return texts


def load_policies(path):
    import json
    with open(path, 'r') as f:
        data = json.load(f)
    
    return [item["content"] for item in data]