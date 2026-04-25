import json
from from_scratch_classifier import (
    load_csv,
    detect_feature_types,
    preprocess,
    build_tree,
    train_test_split,
    evaluate,
    info_gain_numeric,
    info_gain_categorical,
)


def normalize_target(rows, target='Loan_Status'):
    for r in rows:
        v = r.get(target, '')
        if v is None or v == '':
            continue
        if isinstance(v, str):
            vv = v.strip().upper()
            if vv == 'Y':
                r[target] = '1'
            elif vv == 'N':
                r[target] = '0'
            else:
                # if already numeric-like, leave
                r[target] = vv


def build_mappings(data, features, feature_types):
    mappings = {}
    for f in features:
        if feature_types.get(f) != 'numeric':
            cats = sorted({r[f] for r in data})
            mappings[f] = {str(i): v for i, v in enumerate(cats)}
    return mappings


def dataset_description():
    desc = {
        'Loan_ID': 'Unique Loan ID',
        'Gender': 'Gender of applicant (Male/Female)',
        'Married': 'Marital status (Yes/No)',
        'Dependents': 'Number of dependents (0,1,2,3+)',
        'Education': 'Education level (Graduate/Not Graduate)',
        'Self_Employed': 'Self employed (Yes/No)',
        'ApplicantIncome': 'Applicant income (numeric)',
        'CoapplicantIncome': 'Coapplicant income (numeric)',
        'LoanAmount': 'Loan amount (numeric)',
        'Loan_Amount_Term': 'Loan term in months (numeric)',
        'Credit_History': 'Credit history meets guidelines (1.0 or 0.0)',
        'Property_Area': 'Property area type (Urban/Semiurban/Rural)',
        'Loan_Status': 'Target: Loan approved (Y) or not (N)'
    }
    print('\nDataset description:')
    for k, v in desc.items():
        print(' - {}: {}'.format(k, v))


def missing_summary(rows):
    cols = rows[0].keys() if rows else []
    miss = {c: 0 for c in cols}
    for r in rows:
        for c in cols:
            if r.get(c, '') in (None, ''):
                miss[c] += 1
    print('\nMissing values:')
    for c, v in miss.items():
        print(' - {}: {}'.format(c, v))


def numeric_stats(data, features, feature_types):
    nums = [f for f in features if feature_types.get(f) == 'numeric']
    print('\nNumeric feature summary:')
    for f in nums:
        vals = [r[f] for r in data]
        if not vals:
            continue
        n = len(vals)
        s = sum(vals)
        mean = s / n
        ss = sum((x-mean)**2 for x in vals)
        std = (ss / n) ** 0.5
        vals_sorted = sorted(vals)
        mn = vals_sorted[0]
        mx = vals_sorted[-1]
        med = vals_sorted[n//2]
        print(' - {}: n={} min={} max={} mean={:.2f} median={} std={:.2f}'.format(f, n, mn, mx, mean, med, std))


def categorical_summary(data, features, feature_types, target):
    cats = [f for f in features if feature_types.get(f) != 'numeric']
    print('\nCategorical feature summary and approval rates:')
    for f in cats:
        counts = {}
        rates = {}
        for r in data:
            val = r[f]
            counts[val] = counts.get(val, 0) + 1
            rates.setdefault(val, {'yes': 0, 'total': 0})
            if r[target] == 1:
                rates[val]['yes'] += 1
            rates[val]['total'] += 1
        print('\n - {}:'.format(f))
        for val, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            yes = rates[val]['yes']
            tot = rates[val]['total']
            rate = yes / tot if tot else 0
            print('    {}: count={} approval_rate={:.2f}'.format(val, cnt, rate))


def feature_info_gain(data, features, feature_types, target):
    gains = []
    for f in features:
        if feature_types.get(f) == 'numeric':
            vals = sorted({r[f] for r in data})
            if len(vals) <= 1:
                continue
            thresholds = [(vals[i] + vals[i+1]) / 2.0 for i in range(len(vals)-1)]
            best = 0.0
            for t in thresholds:
                ig = info_gain_numeric(data, f, t, target)
                if ig > best:
                    best = ig
            gains.append((f, best))
        else:
            ig = info_gain_categorical(data, f, target)
            gains.append((f, ig))
    gains.sort(key=lambda x: -x[1])
    print('\nFeature information gain ranking:')
    for f, g in gains:
        print(' - {}: {:.4f}'.format(f, g))


def confusion_metrics(preds, truths):
    tp = fp = tn = fn = 0
    for p, t in zip(preds, truths):
        if p == 1 and t == 1:
            tp += 1
        elif p == 1 and t == 0:
            fp += 1
        elif p == 0 and t == 0:
            tn += 1
        elif p == 0 and t == 1:
            fn += 1
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp+tn+fp+fn) else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    print('\nConfusion matrix:')
    print(' TP={} FP={}\n FN={} TN={}'.format(tp, fp, fn, tn))
    print(' Accuracy={:.4f} Precision={:.4f} Recall={:.4f} F1={:.4f}'.format(acc, prec, rec, f1))


def print_tree_summary(tree, depth=0, max_lines=10):
    lines = []

    def walk(node, prefix=''):
        if 'value' in node:
            lines.append(prefix + '=> class={}'.format(node['value']))
            return
        f = node.get('feature')
        if 'threshold' in node:
            lines.append(prefix + '{} <= {}'.format(f, node.get('threshold')))
            walk(node.get('left', {}), prefix + '  ')
            lines.append(prefix + '{} > {}'.format(f, node.get('threshold')))
            walk(node.get('right', {}), prefix + '  ')
        else:
            lines.append(prefix + 'split on {}'.format(f))
            for k, v in node.get('branches', {}).items():
                lines.append(prefix + ' branch {}:'.format(k))
                walk(v, prefix + '  ')

    walk(tree)
    print('\nTree summary (first {} lines):'.format(max_lines))
    for L in lines[:max_lines]:
        print('  ' + L)


def main():
    path = 'train_u6lujuX_CVtuZ9i.csv'
    print('Loading', path)
    rows = load_csv(path)

    target = 'Loan_Status'
    exclude = ['Loan_ID']

    normalize_target(rows, target)

    feature_types = detect_feature_types(rows, exclude + [target])
    features = [f for f in feature_types.keys() if f != target]

    data, stats = preprocess(rows, feature_types, target)

    # dataset overview
    dataset_description()
    missing_summary(rows)
    numeric_stats(data, features, feature_types)
    categorical_summary(data, features, feature_types, target)
    feature_info_gain(data, features, feature_types, target)

    train, test = train_test_split(list(data), test_ratio=0.2, seed=42)
    print('Train size:', len(train), 'Test size:', len(test))

    tree = build_tree(train, features, feature_types, target, max_depth=8, min_samples=10)
    acc, preds, truths = evaluate(tree, feature_types, test, target)
    print('Validation accuracy: {:.4f}'.format(acc))
    confusion_metrics(preds, truths)

    # build final on full data
    final_tree = build_tree(data, features, feature_types, target, max_depth=8, min_samples=10)
    mappings = build_mappings(data, features, feature_types)

    bundle = {
        'tree': final_tree,
        'feature_types': feature_types,
        'features': features,
        'stats': stats,
        'mappings': mappings,
    }

    with open('loan_model_bundle.json', 'w', encoding='utf-8') as f:
        json.dump(bundle, f, ensure_ascii=False)

    print('Saved model to loan_model_bundle.json')
    print_tree_summary(final_tree, max_lines=12)


if __name__ == '__main__':
    main()
