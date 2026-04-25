import json
from from_scratch_classifier import predict_one


DESCRIPTIONS = {
    'Gender': 'Gender of the applicant (Male/Female).',
    'Married': 'Marital status (Yes/No).',
    'Dependents': 'Number of dependents (0,1,2,3+).',
    'Education': 'Education level (Graduate/Not Graduate).',
    'Self_Employed': 'Whether self employed (Yes/No).',
    'ApplicantIncome': 'Applicant monthly income (numeric).',
    'CoapplicantIncome': 'Coapplicant monthly income (numeric).',
    'LoanAmount': 'Loan amount in thousands (numeric).',
    'Loan_Amount_Term': 'Term of loan in months (numeric).',
    'Credit_History': 'Credit history meets guidelines (1.0 = yes, 0.0 = no).',
    'Property_Area': 'Area type of property (Urban/Semiurban/Rural).'
}


def load_model(path='loan_model_bundle.json'):
    with open(path, encoding='utf-8') as f:
        bundle = json.load(f)
    mappings = {}
    for k, m in bundle.get('mappings', {}).items():
        try:
            mappings[k] = {int(kk): vv for kk, vv in m.items()}
        except Exception:
            mappings[k] = m
    return bundle['tree'], bundle.get('feature_types', {}), bundle.get('features', []), bundle.get('stats', {}), mappings


def prompt_for(f, feature_types, mappings, stats):
    desc = DESCRIPTIONS.get(f, '')
    if desc:
        print('\n' + desc)
    if feature_types.get(f) == 'numeric':
        mm = stats.get('minmax', {}).get(f, {})
        median = stats.get('medians', {}).get(f)
        if median is None:
            median = (mm.get('min', 0) + mm.get('max', 0)) / 2 if mm else 0.0
        v = input(f + ' (numeric) [default {}]: '.format(median)).strip()
        if v == '':
            return float(median)
        try:
            return float(v)
        except:
            print('Invalid numeric, using default')
            return float(median)
    else:
        opts = mappings.get(f, {})
        if opts:
            print('Options:')
            for i, val in sorted(opts.items()):
                print('  {i}: {val}'.format(i=i, val=val))
            v = input('Enter option number (blank = default): ').strip()
            if v == '':
                return next(iter(opts.values()))
            try:
                return opts.get(int(v), next(iter(opts.values())))
            except:
                print('Invalid option, using default')
                return next(iter(opts.values()))


def main():
    try:
        tree, feature_types, features, stats, mappings = load_model('loan_model_bundle.json')
    except FileNotFoundError:
        print('loan_model_bundle.json not found. Run loan_train.py first.')
        return

    record = {}
    print('Provide values for prediction (press Enter to accept default).')
    for f in features:
        record[f] = prompt_for(f, feature_types, mappings, stats)

    pred = predict_one(record, tree, feature_types)
    print('\nPrediction: {}\n'.format('Loan Approved (Y)' if pred == 1 else 'Loan Rejected (N)'))


if __name__ == '__main__':
    main()
