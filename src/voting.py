from collections import Counter, deque


def iou(a, b):
    overlap_width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = overlap_width * overlap_height
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


class TemporalVoting:
    def __init__(self, window=60, threshold=0.7):
        if window < 1 or not 0 <= threshold <= 1:
            raise ValueError("Janela positiva e IoU em [0, 1] são obrigatórios.")
        self.history = deque(maxlen=window)
        self.threshold = threshold

    def update(self, detections):
        """Vota sobre inferências brutas dos X frames anteriores e do frame atual."""
        detections = tuple(detections)
        votes = [Counter([label]) for _, label in detections]
        for previous in reversed(self.history):
            matches = []
            for i, (box, _) in enumerate(detections):
                for j, (old_box, _) in enumerate(previous):
                    overlap = iou(box, old_box)
                    if overlap > self.threshold:
                        matches.append((overlap, i, j))
            used_current, used_previous = set(), set()
            for _, i, j in sorted(matches, key=lambda pair: -pair[0]):
                if i not in used_current and j not in used_previous:
                    votes[i][previous[j][1]] += 1
                    used_current.add(i)
                    used_previous.add(j)
        self.history.append(detections)
        return [(box, counts.most_common(1)[0][0])
                for (box, _), counts in zip(detections, votes)]
