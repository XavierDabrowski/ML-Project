# Train or fine-tune a CNN that predicts probabilities for ages 0 through 116.
# Sum the age probabilities within each group for five-class validation.

"""Exact-age distribution learning using your trained 128px ordinal feature extractor.
Run: python main_age_distribution.py
Uses same train/validation membership as main_ordinal.py; never evaluates test.
This changes the target and removes class weights (accuracy-oriented experiment).
"""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score

SEED = 42
IMG_SIZE = (128,128)
BATCH_SIZE = 32
AGE_BINS = np.arange(117, dtype=np.float32)  # 0..116 inclusive
SIGMA = 2.0
GROUPS = np.searchsorted([15,26,40,60], AGE_BINS, side='right')
GROUP_MATRIX = np.eye(5, dtype=np.float32)[GROUPS]
CLASS_NAMES = ['0-14','15-25','26-39','40-59','60+']
SOURCE = Path('models_ordinal/age_group_ordinal_v2.keras')
OUT = Path('models_age_distribution')

def ages_from(paths):
    ages = np.array([int(Path(p).name.split('_')[0]) for p in paths], dtype=np.int32)
    if np.any((ages < 0) | (ages >= len(AGE_BINS))):
        raise ValueError('Age outside 0..116; check the dataset before training.')
    return ages

# Reuse the original age-group stratification so validation membership stays comparable.
def split():
    paths = json.loads(Path('data_files/final_clean_images.json').read_text(encoding='utf-8'))
    old = [int(np.searchsorted([13,20,40,60], int(Path(p).name.split('_')[0]), side='right')) for p in paths]
    train, temp, _, temp_y = train_test_split(paths, old, test_size=.30, stratify=old, random_state=SEED)
    val, _, _, _ = train_test_split(temp, temp_y, test_size=.50, stratify=temp_y, random_state=SEED)
    return train,val

# Give nearby ages partial credit by normalizing a Gaussian around each labelled age.
def soft_targets(ages):
    d = (AGE_BINS[None,:] - ages[:,None]) / SIGMA
    p = np.exp(-.5*d*d)
    return (p/p.sum(axis=1,keepdims=True)).astype(np.float32)

def load(p):
    x = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
    return tf.image.resize(x, IMG_SIZE)/255.0

def training_dataset(paths, ages):
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(paths,dtype=str), soft_targets(ages)))
    # Shuffle filenames rather than decoded images to keep RAM use low.
    ds = ds.shuffle(len(paths),seed=SEED)
    ds = ds.map(lambda p,y:(load(p),y),num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def validation_dataset(paths):
    return tf.data.Dataset.from_tensor_slices(np.asarray(paths,dtype=str)).map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def build_model():
    if not SOURCE.is_file():
        raise SystemExit(f'Missing {SOURCE}')
    old = tf.keras.models.load_model(SOURCE,compile=False)
    if tuple(old.input_shape[1:]) != (*IMG_SIZE,3) or old.output_shape[-1] != 4:
        raise SystemExit('Expected the 128x128 four-output ordinal v2 checkpoint.')
    # Reuse the age-adapted CNN, but replace the old four-output classifier.
    # Retain the augmentation and pooling layers; learn a new Dense head.
    layers = [layer for layer in old.layers if not isinstance(layer,tf.keras.layers.InputLayer)]
    if not isinstance(layers[-2], tf.keras.layers.Dense) or not isinstance(layers[-1],tf.keras.layers.Dense):
        raise SystemExit('Unexpected saved classifier structure.')
    backbone_layers = layers[:-2]
    for layer in backbone_layers:
        layer.trainable=False
    model = tf.keras.Sequential([tf.keras.Input(shape=(*IMG_SIZE,3)), *backbone_layers,
        tf.keras.layers.Dense(128,activation='relu'),
        tf.keras.layers.Dense(len(AGE_BINS),activation='softmax')])
    return model

# Update the end of EfficientNetB0 while keeping its batch-normalization layers frozen.
def fine_tune(model):
    bases=[l for l in model.layers if isinstance(l,tf.keras.Model) and 'efficientnet' in l.name.lower()]
    if len(bases)!=1:
        raise SystemExit('Cannot identify the EfficientNetB0 base.')
    base=bases[0]
    base.trainable=True
    for layer in base.layers[:-40]:
        layer.trainable=False
    for layer in base.layers:
        if isinstance(layer,tf.keras.layers.BatchNormalization):
            layer.trainable=False

# Sum age probabilities by group for classification, and use the expected age for MAE.
def metrics(prob, ages):
    true=GROUPS[ages]
    pred=(prob@GROUP_MATRIX).argmax(axis=1)
    return pred, float(np.mean(pred==true)), float(f1_score(true,pred,labels=range(5),average='macro',zero_division=0)), float(np.mean(np.abs(prob@AGE_BINS-ages)))

class ValidationMetrics(tf.keras.callbacks.Callback):
    def __init__(self, dataset, ages):
        super().__init__()
        self.dataset=dataset
        self.ages=ages
    def on_epoch_end(self, epoch, logs=None):
        _, acc, f1, mae=metrics(self.model.predict(self.dataset,verbose=0),self.ages)
        if logs is not None:
            logs.update(val_group_accuracy=acc,val_macro_f1=f1,val_mae_years=mae)
        print(f' - val_group_accuracy: {acc:.4f} - val_macro_f1: {f1:.4f} - val_mae_years: {mae:.2f}')

def report(model, ds, ages, label):
    pred,acc,f1,mae=metrics(model.predict(ds,verbose=1),ages)
    true=GROUPS[ages]
    print(f'\n{label}: validation accuracy={acc:.2%}, macro F1={f1:.4f}, MAE={mae:.2f} years')
    print(f'Balanced accuracy: {balanced_accuracy_score(true,pred):.4f}')
    print(f'Within one group: {np.mean(np.abs(true-pred)<=1):.2%}')
    print(classification_report(true,pred,labels=range(5),target_names=CLASS_NAMES,zero_division=0))
    return acc

def main():
    tf.keras.utils.set_random_seed(SEED)
    train,val=split()
    for paths in (train,val):
        missing=[p for p in paths if not Path(p).is_file()]
        if missing:
            raise SystemExit(f'Missing {len(missing)} images. First: {missing[0]}')
    tr_age,va_age=ages_from(train),ages_from(val)
    print(f'Train: {len(train)}, validation: {len(val)}. Test unused.')
    print('1. Train new age-distribution head (frozen ordinal v2 backbone)')
    print('2. Fine-tune saved distribution head (last 40 CNN layers)')
    print('3. Validate saved age-distribution checkpoint')
    mode=input('Choose 1, 2 or 3: ').strip()
    OUT.mkdir(exist_ok=True)
    if mode=='1':
        model=build_model()
        lr,epochs,name=1e-3,10,'age_distribution_v1.keras'
    elif mode in ('2','3'):
        files=sorted(OUT.glob('*.keras'))
        if not files:
            raise SystemExit('Train option 1 first.')
        for i,p in enumerate(files,1): print(i,p.name)
        try: choice=int(input('Choose checkpoint: '))
        except ValueError: raise SystemExit('Invalid choice.')
        if not 1<=choice<=len(files): raise SystemExit('Invalid choice.')
        model=tf.keras.models.load_model(files[choice-1],compile=False)
        if model.output_shape[-1]!=len(AGE_BINS): raise SystemExit('Wrong model output.')
        if mode=='2':
            fine_tune(model)
            lr,epochs,name=1e-5,10,'age_distribution_v2.keras'
    else: raise SystemExit('Invalid option.')
    vd=validation_dataset(val)
    if mode in ('1','2'):
        dest=OUT/name
        if dest.exists(): raise SystemExit(f'{dest} already exists. Rename it before rerunning to preserve your experiment.')
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),loss=tf.keras.losses.CategoricalCrossentropy())
        callbacks=[ValidationMetrics(vd,va_age),tf.keras.callbacks.EarlyStopping(monitor='val_group_accuracy',mode='max',patience=4,restore_best_weights=True)]
        # No class weights: optimise for the natural image distribution first.
        # The callback runs the single validation prediction pass each epoch.
        model.fit(training_dataset(train,tr_age),epochs=epochs,callbacks=callbacks,shuffle=False)
        model.save(dest)
        print('Saved:',dest)
    report(model,vd,va_age,'Age-distribution model')

if __name__=='__main__':
    main()
