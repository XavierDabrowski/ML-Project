# Try logistic calibration, probability averaging, and model stacking using
# saved CNNs. Run from the project root with: python archive/try_calibration_ensemble.py

"""Validation-only calibration and ensemble experiment. No CNN training.
Run from ML-Project: python try_calibration_ensemble.py
The held-out half of the existing validation set is not used to fit calibration.
It is still development data, not a new independent test set.
"""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

SEED = 42
MODELS = [
    ('ordinal128', 'models_ordinal/age_group_ordinal_v2.keras', 'ordinal'),
    ('softmax128', 'models_new_groups/age_group_option_a_v2.keras', 'softmax'),
    ('ordinal160', 'models_ordinal_160/age_group_ordinal_160_v2.keras', 'ordinal'),
]

def group(age, old=False):
    return int(np.searchsorted([13,20,40,60] if old else [15,26,40,60], age, side='right'))

def age(path):
    return int(Path(path).name.split('_')[0])

def validation_paths():
    paths = json.loads(Path('data_files/final_clean_images.json').read_text(encoding='utf-8'))
    old = [group(age(p), True) for p in paths]
    _, temp, _, temp_y = train_test_split(paths, old, test_size=.30, stratify=old, random_state=SEED)
    val, _, _, _ = train_test_split(temp, temp_y, test_size=.50, stratify=temp_y, random_state=SEED)
    return val

def predict(path, paths, kind):
    model = tf.keras.models.load_model(path, compile=False)
    h, w, c = model.input_shape[1:]
    if c != 3 or h is None or w is None:
        raise ValueError(f'Unexpected model input shape: {model.input_shape}')
    def load(p):
        x = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
        return tf.image.resize(x, (h,w)) / 255.0
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(paths, dtype=str)).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
    raw = model.predict(ds, verbose=1)
    del model
    tf.keras.backend.clear_session()
    if kind == 'ordinal':
        if raw.shape[1] != 4:
            raise ValueError('Expected four ordinal thresholds')
        # Enforce decreasing cumulative probabilities by sorting. This preserves
        # the original count-above-0.5 prediction, but is not a calibration fit.
        q = np.sort(np.clip(raw, 0, 1), axis=1)[:, ::-1]
        probs = np.column_stack([1-q[:,0], q[:,:-1]-q[:,1:], q[:,-1]])
        pred = (raw >= .5).sum(axis=1)
    else:
        if raw.shape[1] != 5:
            raise ValueError('Expected five softmax outputs')
        probs = raw
        pred = probs.argmax(axis=1)
    probs = np.clip(probs, 1e-6, 1)
    probs /= probs.sum(axis=1, keepdims=True)
    return raw, probs, pred

def report(name, y, pred):
    print(f'{name:30} {accuracy_score(y,pred):8.2%} {f1_score(y,pred,labels=range(5),average="macro",zero_division=0):9.4f} {balanced_accuracy_score(y,pred):9.2%}')

def features(raw, kind):
    if kind == 'ordinal':
        p = np.clip(raw, 1e-5, 1-1e-5)
        return np.log(p/(1-p))
    return np.log(np.clip(raw, 1e-5, 1))

def main():
    paths = validation_paths()
    y = np.array([group(age(p)) for p in paths])
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise SystemExit(f'Missing validation images: {len(missing)}; first: {missing[0]}')
    # Split validation in half for fitting calibration and scoring it on separate images.
    cal, hold = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=73)
    print(f'Calibration: {len(cal)} | Held-out validation comparison: {len(hold)} | Test unused')
    outputs = []
    for name, file, kind in MODELS:
        if not Path(file).is_file():
            if name == 'ordinal128':
                raise SystemExit(f'Missing required checkpoint: {file}')
            print('Skipping missing optional model:', file)
            continue
        print('\nLoading', file)
        raw, probs, pred = predict(file, paths, kind)
        outputs.append((name, probs, pred, features(raw,kind)))
    print('\nHELD-OUT VALIDATION ONLY (same images for every row)')
    print(f'{"Method":30} {"Accuracy":>8} {"Macro F1":>9} {"Balanced":>9}')
    for name, probs, pred, x in outputs:
        report(name+' original', y[hold], pred[hold])
    # Fit only on the calibration half. No parameter tuning on the holdout.
    name, probs, pred, x = outputs[0]
    calibrator = LogisticRegression(C=1.0, max_iter=1000)
    calibrator.fit(x[cal], y[cal])
    report(name+' calibrated', y[hold], calibrator.predict(x[hold]))
    if len(outputs) > 1:
        average = np.mean([o[1] for o in outputs], axis=0)
        report('Equal probability ensemble', y[hold], average[hold].argmax(axis=1))
        x = np.concatenate([o[3] for o in outputs], axis=1)
        stack = LogisticRegression(C=1.0, max_iter=1000)
        stack.fit(x[cal], y[cal])
        report('Calibrated ensemble', y[hold], stack.predict(x[hold]))
    print('\nCompare rows against ordinal128 original on THIS subset, not the full-validation 64.12%.')
    print('No models modified. Calibration is experimental; no final test images read.')

if __name__ == '__main__':
    main()
