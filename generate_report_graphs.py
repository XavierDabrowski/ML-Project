# Recreate the report's dataset charts and validation figures from saved CNN
# checkpoints. The output folder also contains overall and per-class metric CSVs.

"""Generate report figures from the existing age-group CNN checkpoints.
Run from the project: python generate_report_graphs.py
No training, no checkpoint changes and no test-set predictions.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Save figures without opening GUI windows (Linux/Windows).
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
NAMES = ['0-14', '15-25', '26-39', '40-59', '60+']
OLD_NAMES = ['0-12', '13-19', '20-39', '40-59', '60+']
BOUNDARIES = np.array([15, 26, 40, 60])
LABELS = np.arange(5)
COLORS = ['#356B9A', '#D18B37', '#37866E']
AGE_BINS = np.arange(117)
GROUP_MATRIX = np.eye(5)[np.searchsorted(BOUNDARIES, AGE_BINS, side='right')]
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white',
                     'axes.titleweight': 'bold', 'savefig.facecolor': 'white'})


def age_of(path):
    return int(str(path).replace('\\', '/').rsplit('/', 1)[-1].split('_')[0])


def groups(ages, old=False):
    return np.searchsorted([13, 20, 40, 60] if old else BOUNDARIES, ages, side='right')


def split_indices(ages):
    # Match the original two-stage stratification exactly; never reorder JSON.
    old = groups(ages, old=True)
    train, temp, _, temp_y = train_test_split(np.arange(len(ages)), old,
        test_size=.30, stratify=old, random_state=42)
    val, test, _, _ = train_test_split(temp, temp_y, test_size=.50,
        stratify=temp_y, random_state=42)
    return train, val, test


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=300, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)
    print('Saved:', out / name)


def grouped_bars(ax, labels, series, ylabel, percent=False, colors=None):
    x = np.arange(len(labels))
    width = .78 / len(series)
    for i, (name, values) in enumerate(series):
        values = np.asarray(values, dtype=float)
        bars = ax.bar(x + (i-(len(series)-1)/2)*width, values, width,
                      label=name, color=(colors or COLORS)[i % len(colors or COLORS)])
        ax.bar_label(bars, labels=[('—' if not np.isfinite(v) else
                      f'{v:.1f}%' if percent else f'{int(v):,}') for v in values],
                      padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 110 if percent else max(1, max(np.nanmax(v) for _,v in series))*1.18)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.0),
              ncol=min(3,len(series)))


def dataset_figures(out, ages, paths, split, raw_dir):
    fig, ax = plt.subplots(figsize=(10, 4.7))
    bins = np.arange(0, max(117, int(ages.max())+2)) - .5
    ax.hist(ages, bins=bins, color=COLORS[0])
    for b in BOUNDARIES:
        ax.axvline(b-.5, color='#555555', ls='--', lw=1)
    ax.set(title=f'Cleaned UTKFace: age distribution (n={len(ages):,})',
           xlabel='Labelled age (years)', ylabel='Number of images')
    save(fig, out, '01_cleaned_age_distribution.png')

    raw = []
    if raw_dir.is_dir():
        for p in raw_dir.iterdir():
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'):
                try:
                    a = age_of(p)
                    if a >= 0: raw.append((p.name, a))
                except ValueError:
                    continue
    raw_names = {p for p, _ in raw}
    clean_names = {str(p).replace('\\','/').rsplit('/',1)[-1] for p in paths}
    # Build the before-and-after chart only when the raw directory covers the clean list.
    if len(raw) > len(ages) and clean_names.issubset(raw_names):
        raw_ages = np.array([a for _,a in raw])
        fig, ax = plt.subplots(figsize=(10, 5))
        grouped_bars(ax, NAMES, [('Raw folder', np.bincount(groups(raw_ages), minlength=5)),
                    ('Cleaned list', np.bincount(groups(ages), minlength=5))], 'Number of images')
        ax.set_title('Age groups before and after cleaning')
        save(fig, out, '02_before_after_cleaning.png')
        print(f'Raw folder: {len(raw):,} age-labelled images. Confirm this is the original dataset version before citing it.')
    else:
        print('Skipped before/after figure: no verified larger raw folder containing all cleaned filenames.')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, labels, old, title, color in zip(axes, [OLD_NAMES, NAMES], [True,False],
            ['Original age groups','Revised age groups (Option A)'], COLORS):
        counts = np.bincount(groups(ages, old), minlength=5)
        bars = ax.bar(labels, counts, color=color)
        ax.bar_label(bars, labels=[f'{v:,}' for v in counts], padding=3, fontsize=9)
        ax.set_title(title); ax.set_ylim(0, max(np.bincount(groups(ages,True)))*1.15)
        ax.set_xlabel('Age group'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    axes[0].set_ylabel('Number of cleaned images')
    save(fig, out, '03_original_vs_revised_groups.png')

    fig, ax = plt.subplots(figsize=(8, 3.8))
    sizes = [len(s) for s in split]
    left = 0
    for n, label, c in zip(sizes,['Training','Validation','Test (reserved)'],COLORS):
        ax.barh([0], [n], left=left, color=c, height=.45)
        ax.text(left+n/2, 0, f'{label}\n{n:,}\n{n/len(ages):.0%}', ha='center', va='center', color='white', fontsize=10)
        left += n
    ax.set(xlim=(0,len(ages)), yticks=[], xlabel='Number of images', title='Dataset split (seed 42)')
    save(fig, out, '04_dataset_split.png')


# Map each checkpoint's output format to the same five report groups.
def decode(raw, kind):
    expected = {'standard':5,'ordinal':4,'distribution':117}[kind]
    if raw.ndim != 2 or raw.shape[1] != expected or not np.isfinite(raw).all():
        raise ValueError(f'Unexpected {kind} model output: {raw.shape}; expected N x {expected}.')
    if kind == 'ordinal': return (raw >= .5).sum(axis=1), None
    if kind == 'distribution': return (raw @ GROUP_MATRIX).argmax(axis=1), raw @ AGE_BINS
    return raw.argmax(axis=1), None


def evaluate_model(tf, path, kind, paths, batch_size):
    print('\nLoading', path, flush=True)
    model = tf.keras.models.load_model(path, compile=False)
    h,w,c = model.input_shape[1:]
    if (h,w,c) != (128,128,3):
        raise ValueError(f'Expected the 128x128 RGB report checkpoint, got {(h,w,c)}')
    def load(p):
        img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
        return tf.image.resize(img,(h,w)) / 255.0
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(paths,dtype=str))
    ds = ds.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    raw = model.predict(ds, verbose=1)
    pred, expected_age = decode(raw, kind)
    del model, ds, raw
    tf.keras.backend.clear_session()
    return pred, expected_age


def results_figures(out, results, y, ages):
    # Same boundary convention as the existing diagnostic code.
    near = np.min(np.abs(ages[:,None]-BOUNDARIES),axis=1) <= 2
    rows, class_rows = [], []
    for label, path, pred, expected_age in results:
        precision, recall, f1, support = precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
        errors = np.abs(pred-y)
        row = dict(model=label.replace('\n',' '), checkpoint=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            n=len(y), accuracy=accuracy_score(y,pred), macro_f1=f1_score(y,pred,labels=LABELS,average='macro',zero_division=0),
            balanced_accuracy=balanced_accuracy_score(y,pred), within_one=np.mean(errors<=1),
            adjacent_among_errors=np.mean(errors[errors>0]==1) if np.any(errors>0) else np.nan,
            near_n=int(near.sum()), far_n=int((~near).sum()),
            near_accuracy=np.mean(errors[near]==0) if near.any() else np.nan,
            far_accuracy=np.mean(errors[~near]==0) if (~near).any() else np.nan,
            mae_years=np.mean(np.abs(expected_age-ages)) if expected_age is not None else '')
        rows.append(row)
        print(f"{row['model']}: accuracy={row['accuracy']:.2%}, macro F1={row['macro_f1']:.4f}, balanced={row['balanced_accuracy']:.2%}")
        for i in LABELS:
            class_rows.append(dict(model=row['model'],age_group=NAMES[i], precision=precision[i],recall=recall[i],f1=f1[i],support=int(support[i])))
        cm = confusion_matrix(y,pred,labels=LABELS)
        # Normalize by the true group to show how each class's predictions are distributed.
        normalized = np.divide(cm, cm.sum(axis=1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(axis=1,keepdims=True)!=0)
        fig, ax = plt.subplots(figsize=(6.4,5.6))
        im = ax.imshow(normalized,cmap='Blues',vmin=0,vmax=1)
        for i in LABELS:
            for j in LABELS:
                ax.text(j,i,f'{cm[i,j]}\n{normalized[i,j]:.1%}',ha='center',va='center',fontsize=9,color='white' if normalized[i,j]>.55 else '#1b2935')
        ax.set(xticks=LABELS,xticklabels=NAMES,yticks=LABELS,yticklabels=NAMES,xlabel='Predicted age group',ylabel='True age group',title=label.replace('\n',' ')+' — validation confusion matrix')
        fig.colorbar(im,ax=ax,label='Fraction of true age group')
        save(fig,out,f'06_confusion_{len(rows)}.png')
    labels = [r[0] for r in results]
    fig, ax = plt.subplots(figsize=(10,5.4))
    grouped_bars(ax,labels,[(name,[100*r[key] for r in rows]) for name,key in [('Accuracy','accuracy'),('Macro F1 × 100','macro_f1'),('Balanced accuracy','balanced_accuracy')]],'Score (%)',True)
    ax.set_title(f'Comparison of classification methods (validation, n={len(y):,})')
    save(fig,out,'05_model_comparison.png')
    for key,title,file in [('precision','Precision','07_precision.png'),('recall','Recall','08_recall.png'),('f1','F1 score','09_class_f1.png')]:
        fig,ax=plt.subplots(figsize=(11,5.2))
        series=[(r['model'],[100*c[key] for c in class_rows if c['model']==r['model']]) for r in rows]
        grouped_bars(ax,NAMES,series,title+' (%)',True)
        ax.set_title(f'{title} by age group (validation)')
        save(fig,out,file)
    fig,ax=plt.subplots(figsize=(10,5.2))
    grouped_bars(ax,labels,[(f'Near boundary (n={near.sum():,})',[100*r['near_accuracy'] for r in rows]),(f'Away from boundary (n={(~near).sum():,})',[100*r['far_accuracy'] for r in rows])],'Accuracy (%)',True)
    ax.set_title('Effect of proximity to age-group boundaries (within 2 years)')
    save(fig,out,'10_boundary_accuracy.png')
    fig,ax=plt.subplots(figsize=(10,5))
    grouped_bars(ax,labels,[(name,[100*r[key] for r in rows]) for name,key in [('Exact group','accuracy'),('Within one group','within_one')]],'Accuracy (%)',True)
    ax.set_title('Exact vs. within-one-group predictions (validation)')
    save(fig,out,'11_exact_vs_within_one.png')
    fig,ax=plt.subplots(figsize=(8,4.7))
    bars=ax.bar(labels,[100*r['accuracy'] for r in rows],color=COLORS)
    ax.bar_label(bars,labels=[f"{r['accuracy']:.2%}" for r in rows],padding=4)
    ax.set(ylim=(0,100),ylabel='Validation accuracy (%)',title='Accuracy across the three development approaches')
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    save(fig,out,'12_accuracy_progression.png')
    for filename, records in [('model_metrics.csv',rows),('per_class_metrics.csv',class_rows)]:
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    (out/'figure_notes.txt').write_text('All model metrics are validation results on the same images, not final test results.\n'
        'Scores in CSV are fractions (0–1) except MAE in years and counts.\n'
        'Confusion matrices show raw counts and percentages within each true class.\n'
        'Boundary definition matches earlier diagnostics: distance to first age of a new group <= 2 years.\n'
        'Raw folder comparison assumes the folder is the original dataset version.\n'
        'Accuracy progression compares selected checkpoints, not per-epoch training history.\n'
        'Checkpoints differ in training stages and weighting; this is not a controlled ablation.\n'
        'No training or test-set predictions were performed.\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ordinal', type=Path, help='Explicit ordinal checkpoint path (relative to project or absolute).')
    parser.add_argument('--standard',type=Path,default=Path('models_new_groups/age_group_option_a_v2.keras'))
    parser.add_argument('--distribution',type=Path,default=Path('models_age_distribution/age_distribution_v2.keras'))
    parser.add_argument('--raw-dir',type=Path,default=Path('dataset/UTKFace'))
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--dataset-only',action='store_true',help='Generate dataset charts without TensorFlow or checkpoints.')
    args=parser.parse_args()
    out=ROOT/'report_graphs'; out.mkdir(exist_ok=True)
    json_path=ROOT/'data_files/final_clean_images.json'
    if not json_path.is_file(): raise SystemExit(f'Missing {json_path}')
    paths=json.loads(json_path.read_text(encoding='utf-8'))
    ages=np.array([age_of(p) for p in paths],dtype=int)
    if len(ages)==0 or np.any(ages<0): raise SystemExit('Invalid or empty cleaned age list.')
    train,val,test=split_indices(ages)
    print(f'Cleaned: {len(paths):,}; train: {len(train):,}; validation: {len(val):,}; test reserved: {len(test):,}')
    dataset_figures(out,ages,paths,(train,val,test),ROOT/args.raw_dir)
    if args.dataset_only: return
    ordinal=args.ordinal
    if ordinal is None:
        ordinal=Path('models_ordinal/age_group_ordinal_v3.keras')
        if not (ROOT/ordinal).is_file():
            ordinal=Path('models_ordinal/age_group_ordinal_v2.keras')
            print('Ordinal v3 unavailable: explicitly using v2; report graphs will identify v2.')
    configs=[('Standard\n'+args.standard.stem.rsplit('_',1)[-1],ROOT/args.standard,'standard'),
             ('Ordinal\n'+ordinal.stem.rsplit('_',1)[-1],ROOT/ordinal,'ordinal'),
             ('Age distribution\n'+args.distribution.stem.rsplit('_',1)[-1],ROOT/args.distribution,'distribution')]
    for _,p,_ in configs:
        if not p.is_file(): raise SystemExit(f'Missing checkpoint: {p}\nDataset figures saved. Supply the correct checkpoint using --standard, --ordinal or --distribution.')
        with p.open('rb') as f:
            if f.read(50).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise SystemExit(f'{p} is a Git LFS pointer. Run git lfs pull first.')
    val_paths=[str(ROOT/str(paths[i]).replace('\\','/')) for i in val]
    missing=[p for p in val_paths if not Path(p).is_file()]
    if missing: raise SystemExit(f'{len(missing)} validation images missing. First: {missing[0]}')
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError: pass
    results=[]
    for label,path,kind in configs:
        pred,expected_age=evaluate_model(tf,path,kind,val_paths,args.batch_size)
        results.append((label,path,pred,expected_age))
    results_figures(out,results,groups(ages[val]),ages[val])
    print('\nDone. Figures and CSV tables are in',out)


if __name__=='__main__':
    main()
