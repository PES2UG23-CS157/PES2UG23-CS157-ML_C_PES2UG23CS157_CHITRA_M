import numpy as np
from collections import Counter, defaultdict
import math

def get_entropy_of_dataset(data: np.ndarray) -> float:
    target = data[:, -1]
    total = len(target)
    counts = Counter(target)
    entropy = 0.0
    for label, count in counts.items():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy

def get_avg_info_of_attribute(data: np.ndarray, attribute: int) -> float:
    total = len(data)
    values = np.unique(data[:, attribute])
    avg_info = 0.0

    for val in values:
        subset = data[data[:, attribute] == val]
        weight = len(subset) / total
        avg_info += weight * get_entropy_of_dataset(subset)

    return avg_info

def get_information_gain(data: np.ndarray, attribute: int) -> float:
    dataset_entropy = get_entropy_of_dataset(data)
    avg_info = get_avg_info_of_attribute(data, attribute)
    return dataset_entropy - avg_info

def get_selected_attribute(data: np.ndarray):
    n_features = data.shape[1] - 1   
    info_gains = {}

    for attr in range(n_features):
        ig = get_information_gain(data, attr)
        info_gains[attr] = ig

    selected_attribute = max(info_gains, key=info_gains.get)
    return info_gains, selected_attribute

class DecisionTreeID3:
    def __init__(self):
        self.tree = None

    def fit(self, data: np.ndarray, attributes=None):
        target = data[:, -1]

        if len(np.unique(target)) == 1:
            return target[0]

        if data.shape[1] == 1:
            return Counter(target).most_common(1)[0][0]

        _, best_attr = get_selected_attribute(data)
        tree = {best_attr: {}}

        for val in np.unique(data[:, best_attr]):
            subset = data[data[:, best_attr] == val]
            if subset.shape[0] == 0:
                tree[best_attr][val] = Counter(target).most_common(1)[0][0]
            else:
                reduced_subset = np.delete(subset, best_attr, axis=1)
                tree[best_attr][val] = self.fit(reduced_subset)
        self.tree = tree
        return tree

    def predict_one(self, row, tree=None, attributes=None):
        if tree is None:
            tree = self.tree
        if not isinstance(tree, dict):
            return tree

        attr = next(iter(tree))
        value = row[attr]
        if value in tree[attr]:
            subtree = tree[attr][value]
            if isinstance(subtree, dict):
                reduced_row = np.delete(row, attr)
                return self.predict_one(reduced_row, subtree)
            else:
                return subtree
        else:
            return Counter([sub for v in tree[attr].values() for sub in ([v] if not isinstance(v, dict) else [])]).most_common(1)[0][0]

    def predict(self, data: np.ndarray):
        return np.array([self.predict_one(row) for row in data])

