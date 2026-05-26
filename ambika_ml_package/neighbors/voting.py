import numpy as np
from collections import Counter

class MajorityVoting:
    def __init__(self):
        pass

    def predict(self, neighbor_labels):
        """
        neighbor_labels: list or array of k nearest labels
        """
        count = Counter(neighbor_labels)
        # return label with highest frequency
        return count.most_common(1)[0][0]


class WeightedVoting:
    def __init__(self):
        pass

    def predict(self, neighbor_labels, distances):
        """
        neighbor_labels: labels of k neighbors
        distances: corresponding distances of k neighbors

        Closer neighbors get higher weight
        """
        weights = {}

        for label, dist in zip(neighbor_labels, distances):
            weight = 1 / (dist + 1e-8)  # avoid division by zero
            if label in weights:
                weights[label] += weight
            else:
                weights[label] = weight

        # return label with max weight
        return max(weights, key=weights.get)