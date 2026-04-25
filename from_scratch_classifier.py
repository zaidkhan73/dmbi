import csv
import random
import math
from collections import Counter, defaultdict


def load_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
    return rows


def detect_feature_types(rows, exclude):
    cols = [c for c in rows[0].keys() if c not in exclude]
    types = {}
    for c in cols:
        numeric_count = 0
        total = 0
        for r in rows:
            v = r.get(c, '')
            if v is None or v == '':
                continue
            total += 1
            try:
                float(v)
                numeric_count += 1
            except:
                pass
        types[c] = 'numeric' if total and numeric_count/total > 0.6 else 'categorical'
    return types


def preprocess(rows, feature_types, target):
    data = []
    medians = {}
    modes = {}
    for f, t in feature_types.items():
        vals = [r[f] for r in rows if r.get(f, '') not in (None, '')]
        if t == 'numeric':
            nums = []
            for v in vals:
                try:
                    nums.append(float(v))
                except:
                    pass
            nums.sort()
            medians[f] = nums[len(nums)//2] if nums else 0.0
        else:
            cnt = Counter(vals)
            modes[f] = cnt.most_common(1)[0][0] if cnt else ''

    for r in rows:
        item = {}
        skip = False
        for f, t in feature_types.items():
            v = r.get(f, '')
            if v is None or v == '':
                item[f] = medians[f] if t == 'numeric' else modes.get(f, '')
            else:
                if t == 'numeric':
                    try:
                        item[f] = float(v)
                    except:
                        item[f] = medians[f]
                else:
                    item[f] = v.strip()
        y = r.get(target, '')
        if y in (None, ''):
            continue
        try:
            item[target] = int(y)
        except:
            # if y is non-numeric, try mapping common labels
            yy = str(y).strip().upper()
            if yy in ('Y', 'YES', 'TRUE'):
                item[target] = 1
            elif yy in ('N', 'NO', 'FALSE'):
                item[target] = 0
            else:
                try:
                    item[target] = int(float(yy))
                except:
                    continue
        data.append(item)
    stats = {'medians': medians, 'modes': modes}
    return data, stats


def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    cnt = Counter(labels)
    ent = 0.0
    for v in cnt.values():
        p = v / n
        ent -= p * math.log2(p)
    return ent


def partition_numeric(data, feature, threshold):
    left = []
    right = []
    for r in data:
        if r[feature] <= threshold:
            left.append(r)
        else:
            right.append(r)
    return left, right


def partition_categorical(data, feature):
    groups = defaultdict(list)
    for r in data:
        groups[r[feature]].append(r)
    return groups


def info_gain_numeric(data, feature, threshold, target):
    base = entropy([r[target] for r in data])
    left, right = partition_numeric(data, feature, threshold)
    n = len(data)
    ent = 0.0
    for part in (left, right):
        if not part:
            continue
        ent += (len(part)/n) * entropy([r[target] for r in part])
    return base - ent


def info_gain_categorical(data, feature, target):
    base = entropy([r[target] for r in data])
    groups = partition_categorical(data, feature)
    n = len(data)
    ent = 0.0
    for g in groups.values():
        ent += (len(g)/n) * entropy([r[target] for r in g])
    return base - ent


def best_split(data, features, feature_types, target):
    best = None
    best_score = 0.0
    best_extra = None
    for f in features:
        if feature_types[f] == 'numeric':
            vals = sorted({r[f] for r in data})
            if len(vals) <= 1:
                continue
            thresholds = [(vals[i] + vals[i+1]) / 2.0 for i in range(len(vals)-1)]
            for t in thresholds:
                ig = info_gain_numeric(data, f, t, target)
                if ig > best_score:
                    best_score = ig
                    best = f
                    best_extra = t
        else:
            ig = info_gain_categorical(data, f, target)
            if ig > best_score:
                best_score = ig
                best = f
                best_extra = None
    return best, best_extra, best_score


def majority_label(data, target):
    cnt = Counter([r[target] for r in data])
    return cnt.most_common(1)[0][0]


def build_tree(data, features, feature_types, target, depth=0, max_depth=6, min_samples=5):
    labels = [r[target] for r in data]
    if not data:
        return {'value': 0}
    if len(set(labels)) == 1:
        return {'value': labels[0]}
    if not features or depth >= max_depth or len(data) <= min_samples:
        return {'value': majority_label(data, target)}

    best, extra, score = best_split(data, features, feature_types, target)
    if best is None or score <= 0:
        return {'value': majority_label(data, target)}

    node = {'feature': best}
    if feature_types[best] == 'numeric':
        node['threshold'] = extra
        left, right = partition_numeric(data, best, extra)
        node['left'] = build_tree(left, features, feature_types, target, depth+1, max_depth, min_samples)
        node['right'] = build_tree(right, features, feature_types, target, depth+1, max_depth, min_samples)
    else:
        node['branches'] = {}
        groups = partition_categorical(data, best)
        for val, group in groups.items():
            node['branches'][val] = build_tree(group, [f for f in features if f != best], feature_types, target, depth+1, max_depth, min_samples)
    return node


def predict_one(r, tree, feature_types):
    node = tree
    while True:
        if 'value' in node:
            return node['value']
        f = node['feature']
        if feature_types[f] == 'numeric':
            th = node.get('threshold', 0)
            if r[f] <= th:
                node = node['left']
            else:
                node = node['right']
        else:
            v = r.get(f, '')
            node = node['branches'].get(v)
            if node is None:
                return 0


def train_test_split(data, test_ratio=0.2, seed=1):
    random.Random(seed).shuffle(data)
    n = int(len(data)*(1-test_ratio))
    return data[:n], data[n:]


def evaluate(clf_tree, feature_types, test, target):
    preds = [predict_one(r, clf_tree, feature_types) for r in test]
    truths = [r[target] for r in test]
    correct = sum(1 for p, t in zip(preds, truths) if p == t)
    acc = correct / len(test) if test else 0.0
    return acc, preds, truths
