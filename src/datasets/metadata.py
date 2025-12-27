import json

def save_metadata(path, info):
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
