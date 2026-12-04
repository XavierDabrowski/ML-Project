# Continue training the v2 age-distribution checkpoint on a GPU. Each run
# writes its checkpoint, settings, and metrics to a timestamped experiment folder.

"""Continue training age_distribution_v2.keras without changing report models.
Run from ML-Project: python train_experimental.py --epochs 50
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'models_age_distribution/age_distribution_v2.keras'
SEED = 42
IMG_SIZE = (128, 128)
AGE_BINS = np.arange(117, dtype=np.float32)
BOUNDARIES = [15, 26, 40, 60]
GROUPS = np.searchsorted(BOUNDARIES, AGE_BINS, side='right')
GROUP_MATRIX = np.eye(5, dtype=np.float32)[GROUPS]
NAMES = ['0-14', '15-25', '26-39', '40-59', '60+']
SIGMA = 2.0


def get_data(batch_size):
    raw = json.loads((ROOT / 'data_files/final_clean_images.json').read_text(encoding='utf-8'))
    # Keep the original JSON order and stratification, even on Linux.
    paths = [str(ROOT / str(p).replace('\\', '/')) for p in raw]
    ages = np.array([int(Path(p).name.split('_')[0]) for p in paths], dtype=np.int32)
    if np.any((ages < 0) | (ages > 116)):
        raise ValueError('Expected ages between 0 and 116.')
    old_groups = np.searchsorted([13, 20, 40, 60], ages, side='right')
    train, temp, _, temp_y = train_test_split(np.arange(len(paths)), old_groups,
        test_size=.30, stratify=old_groups, random_state=SEED)
    val, _, _, _ = train_test_split(temp, temp_y, test_size=.50,
        stratify=temp_y, random_state=SEED)
    paths = np.asarray(paths, dtype=str)
    missing = [p for p in paths[np.concatenate([train, val])] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} images missing. First: {missing[0]}')
    print(f'Train: {len(train)}, validation: {len(val)}. Test unused.')

    def load_image(path):
        image = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.image.resize(image, IMG_SIZE) / 255.0

    # Build soft age targets so a prediction close to the labelled age gets partial credit.
    d = (AGE_BINS[None, :] - ages[train, None]) / SIGMA
    targets = np.exp(-0.5 * d ** 2)
    targets = (targets / targets.sum(axis=1, keepdims=True)).astype(np.float32)
    train_ds = tf.data.Dataset.from_tensor_slices((paths[train], targets))
    train_ds = train_ds.shuffle(len(train), seed=SEED)
    train_ds = train_ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices(paths[val])
    val_ds = val_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, ages[val]


def evaluate(model, ds, ages, detailed=False):
    # Use grouped probability for classification and expected age for the error in years.
    prob = model.predict(ds, verbose=0)
    pred = (prob @ GROUP_MATRIX).argmax(axis=1)
    true = GROUPS[ages]
    scores = {
        'val_group_accuracy': float(np.mean(pred == true)),
        'val_macro_f1': float(f1_score(true, pred, labels=range(5), average='macro', zero_division=0)),
        'val_balanced_accuracy': float(balanced_accuracy_score(true, pred)),
        'val_within_one': float(np.mean(np.abs(true - pred) <= 1)),
        'val_mae_years': float(np.mean(np.abs(prob @ AGE_BINS - ages))),
    }
    if detailed:
        print(classification_report(true, pred, labels=range(5), target_names=NAMES, zero_division=0))
    return scores


class ValidationMetrics(tf.keras.callbacks.Callback):
    def __init__(self, dataset, ages):
        super().__init__()
        self.dataset, self.ages = dataset, ages

    def on_epoch_end(self, epoch, logs=None):
        scores = evaluate(self.model, self.dataset, self.ages)
        if logs is not None:
            logs.update(scores)
        print(' | '.join(f'{k}: {v:.4f}' for k, v in scores.items()))


def plot_history(csv_path, out, baseline):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with csv_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    epochs = [int(r['epoch']) + 1 for r in rows]
    for key, label in [('val_group_accuracy', 'Validation group accuracy'),
                       ('val_macro_f1', 'Validation macro F1'),
                       ('val_mae_years', 'Validation age MAE (years)'),
                       ('loss', 'Training loss')]:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epochs, [float(r[key]) for r in rows], marker='o', markersize=3)
        if key in baseline:
            ax.axhline(baseline[key], linestyle='--', label='Original v2 baseline')
            ax.legend()
        ax.set(xlabel='Additional epoch', ylabel=label, title=label)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(out / f'{key}.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--unfreeze', type=int, default=60)
    parser.add_argument('--lr', type=float, default=5e-6)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.unfreeze) < 1 or args.lr <= 0:
        parser.error('Training parameters must be positive.')

    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise SystemExit('No TensorFlow GPU found. Activate your Linux GPU-enabled .venv first.')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print('GPU:', gpus)
    tf.keras.utils.set_random_seed(SEED)
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    train_ds, val_ds, val_ages = get_data(args.batch_size)
    model = tf.keras.models.load_model(SOURCE, compile=False)
    if tuple(model.input_shape[1:]) != (*IMG_SIZE, 3) or model.output_shape[-1] != 117:
        raise ValueError('Expected 128x128 RGB input and 117 age outputs.')
    bases = [l for l in model.layers if isinstance(l, tf.keras.Model) and 'efficientnet' in l.name.lower()]
    if len(bases) != 1:
        raise ValueError('Could not identify the nested EfficientNet backbone.')
    base = bases[0]
    if args.unfreeze > len(base.layers):
        parser.error('--unfreeze exceeds the number of backbone layers.')
    # Train only the requested tail of the backbone, with batch-normalization layers frozen.
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= len(base.layers) - args.unfreeze
                           and not isinstance(layer, tf.keras.layers.BatchNormalization))
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            layer.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss='categorical_crossentropy')

    out = ROOT / 'models_age_distribution' / 'experiments' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    best_path = out / 'age_distribution_v3_experimental.keras'
    csv_path = out / 'training_history.csv'
    baseline = evaluate(model, val_ds, val_ages)
    print('Original v2 baseline:', baseline)
    (out / 'baseline.json').write_text(json.dumps(baseline, indent=2))
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=2))
    # Preserve the baseline as a fallback, even if all additional epochs are worse.
    model.save(best_path)
    monitor = 'val_group_accuracy'
    # Compute validation metrics first so the following callbacks can read group accuracy.
    callbacks = [
        ValidationMetrics(val_ds, val_ages),
        tf.keras.callbacks.ModelCheckpoint(str(best_path), monitor=monitor, mode='max',
            save_best_only=True, initial_value_threshold=baseline[monitor], verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode='max', factor=.5,
            patience=4, min_lr=min(1e-7, args.lr), verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor=monitor, mode='max', patience=10,
            baseline=baseline[monitor], restore_best_weights=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(csv_path)),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    print('Saving experiment to:', out)
    try:
        model.fit(train_ds, epochs=args.epochs, callbacks=callbacks)
    except KeyboardInterrupt:
        print('\nStopped manually. Using the best saved checkpoint.')
    # Use the saved best checkpoint, not the last epoch or early stopping weights.
    best = tf.keras.models.load_model(best_path, compile=False)
    final = evaluate(best, val_ds, val_ages, detailed=True)
    print('\nBaseline vs best saved model:')
    for k in baseline:
        print(f'{k}: {baseline[k]:.4f} -> {final[k]:.4f}')
    improvement = 100 * (final[monitor] - baseline[monitor])
    print(f'Accuracy change: {improvement:+.2f} percentage points')
    if improvement <= 0:
        print('No improvement over original v2; saved model retains baseline weights.')
    (out / 'best_metrics.json').write_text(json.dumps(final, indent=2))
    if csv_path.exists():
        plot_history(csv_path, out, baseline)
    print('Results saved in:', out)


if __name__ == '__main__':
    main()
