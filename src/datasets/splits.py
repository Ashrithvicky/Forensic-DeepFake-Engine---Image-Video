import random

def split_dataset(files, ratios=(0.7, 0.15, 0.15)):
    random.shuffle(files)
    n = len(files)
    return (
        files[:int(n*ratios[0])],
        files[int(n*ratios[0]):int(n*(ratios[0]+ratios[1]))],
        files[int(n*(ratios[0]+ratios[1])):]
    )
