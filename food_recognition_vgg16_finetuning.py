"""
================================================================================
CASE STUDY: Food Recognition using Fine-Tuned VGG16
================================================================================
Objective  : Classify food images into 5 categories:
             Pizza / Sushi / Burger / Salad / Ice Cream
Dataset    : Synthetic dataset generated on-the-fly (replace with real data)
             Real dataset option: Food-101 (available on Kaggle / TF Datasets)
Model      : VGG16 pretrained on ImageNet, fine-tuned for 5-class classification
Framework  : TensorFlow / Keras
================================================================================

INSTALLATION:
    pip install tensorflow numpy matplotlib scikit-learn seaborn opencv-python

FOLDER STRUCTURE (auto-created):
    dataset/
        train/  val/  test/
            pizza/ sushi/ burger/ salad/ ice_cream/
    outputs/
        best_model.keras
        training_history.png      ← accuracy & loss curves (both phases)
        per_class_accuracy.png    ← bar chart per food category
        learning_rate_curve.png   ← LR schedule across epochs
================================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import cv2
import tensorflow as tf

from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Flatten, Dense, Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, LambdaCallback
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow  :", tf.__version__)
print("GPU devices :", tf.config.list_physical_devices('GPU'))


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
class Config:
    # ── Dataset ──────────────────────────────────────────────────────────
    IMG_SIZE        = (224, 224)          # VGG16 expected input
    BATCH_SIZE      = 32
    NUM_CLASSES     = 5
    CLASS_NAMES     = ['pizza', 'sushi', 'burger', 'salad', 'ice_cream']

    # ── Paths ─────────────────────────────────────────────────────────────
    DATASET_DIR     = 'dataset'
    OUTPUT_DIR      = 'outputs'
    MODEL_PATH      = 'outputs/best_model.keras'

    # ── Phase 1: Feature Extraction (base frozen) ─────────────────────────
    PHASE1_EPOCHS   = 12
    PHASE1_LR       = 1e-3

    # ── Phase 2: Fine-Tuning (top conv blocks unfrozen) ───────────────────
    PHASE2_EPOCHS   = 20
    PHASE2_LR       = 1e-5
    # VGG16 layers to unfreeze: block4 + block5 (~last 8 conv layers)
    UNFREEZE_FROM   = 'block4_conv1'

    # ── Regularisation ────────────────────────────────────────────────────
    DROPOUT_RATE    = 0.5

cfg = Config()
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. SYNTHETIC DATASET GENERATOR
#    Each food class gets a distinct colour palette to make classes separable.
#    Replace with real Food-101 loader for production use.
# ─────────────────────────────────────────────────────────────────────────────
def create_synthetic_dataset(
    base_dir: str,
    samples_per_split: dict = None,
    img_size: tuple = (224, 224)
) -> None:
    """
    Generates synthetic food images using colour profiles + simple texture
    primitives. Each class has a characteristic colour + blob pattern.

    Real-data replacement:
        import tensorflow_datasets as tfds
        ds, info = tfds.load('food101', with_info=True, as_supervised=True)

    Color profiles (BGR for OpenCV):
        pizza      → warm orange/yellow (melted cheese + tomato)
        sushi      → white + pink tones  (rice + salmon)
        burger     → brown + tan         (bun + patty)
        salad      → bright green        (lettuce)
        ice_cream  → pastel pink/white   (cream)
    """
    if samples_per_split is None:
        samples_per_split = {'train': 200, 'val': 50, 'test': 40}

    food_profiles = {
        #  class          mean_BGR               std   blob_color_BGR
        'pizza':      ([50,  140, 200], 35, [30, 80, 170]),
        'sushi':      ([180, 160, 200], 25, [120, 100, 200]),
        'burger':     ([40,  100, 130], 30, [20,  60,  90]),
        'salad':      ([50,  170,  70], 30, [30, 130,  50]),
        'ice_cream':  ([210, 190, 220], 20, [200, 160, 210]),
    }

    print("\n[Dataset] Generating synthetic food images …")
    for split, n in samples_per_split.items():
        for cls, (mean_bgr, std, blob_bgr) in food_profiles.items():
            folder = os.path.join(base_dir, split, cls)
            os.makedirs(folder, exist_ok=True)
            existing = len(os.listdir(folder))
            if existing >= n:
                continue
            for i in range(existing, n):
                img = np.random.normal(loc=mean_bgr,
                                       scale=std,
                                       size=(*img_size, 3)).clip(0, 255)
                # Add circular blobs to simulate food texture
                num_blobs = random.randint(4, 12)
                for _ in range(num_blobs):
                    cx = random.randint(15, img_size[1] - 15)
                    cy = random.randint(15, img_size[0] - 15)
                    r  = random.randint(8, 30)
                    cv2.circle(img, (cx, cy), r, blob_bgr, -1)

                img = img.astype(np.uint8)
                # Light Gaussian blur for realism
                img = cv2.GaussianBlur(img, (3, 3), 0)
                path = os.path.join(folder, f"{cls}_{i:04d}.jpg")
                cv2.imwrite(path, img)

    print("[Dataset] Done. Image counts:")
    for split in samples_per_split:
        row = {cls: len(os.listdir(os.path.join(base_dir, split, cls)))
               for cls in cfg.CLASS_NAMES}
        print(f"  {split:5s}: {row}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def build_generators(dataset_dir: str, cfg: Config):
    """
    Data augmentation strategy for food images:
      - Rotation       : plated food can appear at any angle
      - Horizontal flip: symmetric dishes (pizza, salad)
      - Zoom           : close-up vs full-plate shots vary
      - Brightness     : restaurant lighting differs widely
      - Width/height shift: centering of dish varies

    preprocess_input applies VGG16's channel-wise mean subtraction
    (same normalisation used during ImageNet training).
    """
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.75, 1.25],
        shear_range=8,
        fill_mode='reflect',
    )
    val_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    common = dict(
        target_size=cfg.IMG_SIZE,
        batch_size=cfg.BATCH_SIZE,
        class_mode='categorical',
        classes=cfg.CLASS_NAMES,
        seed=SEED,
    )

    train_gen = train_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'train'), shuffle=True,  **common)
    val_gen   = val_test_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'val'),   shuffle=False, **common)
    test_gen  = val_test_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'test'),  shuffle=False, **common)

    print(f"\n[Data] Class map : {train_gen.class_indices}")
    print(f"       Train      : {train_gen.samples} images")
    print(f"       Validation : {val_gen.samples}   images")
    print(f"       Test       : {test_gen.samples}  images")
    return train_gen, val_gen, test_gen


# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL ARCHITECTURE  –  Modified VGG16
# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg: Config, trainable_base: bool = False) -> Model:
    """
    VGG16 Architecture (modified):

    Original VGG16 top:
        Flatten → FC(4096) → FC(4096) → FC(1000, softmax)

    Our modified top (lighter, regularised):
        Flatten
          │
        Dense(1024, ReLU) + BatchNorm + Dropout(0.5)
          │
        Dense(512,  ReLU) + BatchNorm + Dropout(0.4)
          │
        Dense(NUM_CLASSES, Softmax)

    Why VGG16 for food?
      - Deep convolutional stack captures fine texture (crust, rice grains)
      - Simple sequential layout is easy to partially unfreeze
      - Well-studied transfer learning behaviour
      - Replacing the original large FC layers with smaller ones reduces
        overfitting on smaller food datasets
    """
    base = VGG16(
        include_top=False,          # Remove original FC layers
        weights='imagenet',
        input_shape=(*cfg.IMG_SIZE, 3)
    )
    base.trainable = trainable_base

    inputs = Input(shape=(*cfg.IMG_SIZE, 3), name='food_input')
    x = base(inputs, training=trainable_base)

    # ── Custom classification head ────────────────────────────────────────
    x = Flatten(name='flatten')(x)

    x = Dense(1024, activation='relu', name='fc1')(x)
    x = BatchNormalization(name='bn1')(x)
    x = Dropout(cfg.DROPOUT_RATE, name='drop1')(x)

    x = Dense(512, activation='relu', name='fc2')(x)
    x = BatchNormalization(name='bn2')(x)
    x = Dropout(0.4, name='drop2')(x)

    outputs = Dense(cfg.NUM_CLASSES, activation='softmax',
                    name='food_predictions')(x)

    model = Model(inputs, outputs, name='FoodRecognition_VGG16')

    total  = model.count_params()
    frozen = sum(tf.size(w).numpy() for w in model.non_trainable_weights)
    print(f"\n[Model] Total params    : {total:,}")
    print(f"[Model] Trainable params : {total - frozen:,}")
    print(f"[Model] Frozen params    : {frozen:,}")
    return model


def unfreeze_top_blocks(model: Model, from_layer_name: str) -> Model:
    """
    Unfreeze VGG16 from `from_layer_name` onward.

    VGG16 block structure:
        block1_conv1/2  →  simple edges
        block2_conv1/2  →  corners, gradients
        block3_conv1/2/3→  textures (keep frozen – generalise well)
        block4_conv1/2/3→  complex patterns (unfreeze – food-specific)
        block5_conv1/2/3→  high-level features (unfreeze)

    Using a very low LR in Phase 2 prevents catastrophic forgetting
    of useful low-level ImageNet features.
    """
    base = model.get_layer('vgg16')
    base.trainable = True

    found = False
    for layer in base.layers:
        if layer.name == from_layer_name:
            found = True
        layer.trainable = found

    n_trainable = sum(1 for l in base.layers if l.trainable)
    print(f"\n[Fine-tune] Unfreezing from  : '{from_layer_name}'")
    print(f"[Fine-tune] Trainable layers : {n_trainable}/{len(base.layers)}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train_model(train_gen, val_gen, cfg: Config):
    """
    Two-phase training:

    ┌─────────────────────────────────────────────────────────────────┐
    │ Phase 1 – Feature Extraction                                    │
    │   VGG16 base: FROZEN                                            │
    │   LR = 1e-3  (safe to use higher LR on fresh head weights)      │
    │   Goal: quickly teach the new head to use VGG16 features        │
    └─────────────────────────────────────────────────────────────────┘
    ┌─────────────────────────────────────────────────────────────────┐
    │ Phase 2 – Fine-Tuning                                           │
    │   VGG16 block4 + block5: UNFROZEN                               │
    │   LR = 1e-5  (very low to avoid destroying ImageNet features)   │
    │   Goal: adapt food-specific conv filters                        │
    └─────────────────────────────────────────────────────────────────┘
    """
    lr_log = []   # track LR for visualisation

    def log_lr(epoch, logs):
        lr = float(tf.keras.backend.get_value(model.optimizer.learning_rate))
        lr_log.append(lr)

    history_all = {}

    # ── Phase 1 ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PHASE 1 — Feature Extraction  (base frozen)")
    print("="*60)

    model = build_model(cfg, trainable_base=False)
    model.compile(
        optimizer=Adam(learning_rate=cfg.PHASE1_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    callbacks_p1 = [
        EarlyStopping(monitor='val_accuracy', patience=6,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(cfg.MODEL_PATH, monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.4,
                          patience=3, min_lr=1e-7, verbose=1),
        LambdaCallback(on_epoch_end=log_lr),
    ]

    hist1 = model.fit(
        train_gen, epochs=cfg.PHASE1_EPOCHS,
        validation_data=val_gen, callbacks=callbacks_p1, verbose=1
    )
    history_all['phase1'] = hist1.history
    n_p1 = len(hist1.history['loss'])

    # ── Phase 2 ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PHASE 2 — Fine-Tuning  (block4 + block5 unfrozen)")
    print("="*60)

    model = unfreeze_top_blocks(model, from_layer_name=cfg.UNFREEZE_FROM)
    model.compile(
        optimizer=Adam(learning_rate=cfg.PHASE2_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks_p2 = [
        EarlyStopping(monitor='val_accuracy', patience=8,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(cfg.MODEL_PATH, monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                          patience=4, min_lr=1e-8, verbose=1),
        LambdaCallback(on_epoch_end=log_lr),
    ]

    hist2 = model.fit(
        train_gen, epochs=cfg.PHASE2_EPOCHS,
        validation_data=val_gen, callbacks=callbacks_p2, verbose=1
    )
    history_all['phase2'] = hist2.history

    return model, history_all, lr_log, n_p1


# ─────────────────────────────────────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(model: Model, test_gen, cfg: Config) -> dict:
    print("\n[Evaluate] Running on test set …")
    test_gen.reset()
    loss, acc = model.evaluate(test_gen, verbose=1)
    print(f"\n  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {acc:.4f}")

    test_gen.reset()
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred,
                                 target_names=cfg.CLASS_NAMES))
    return {'y_true': y_true, 'y_pred': y_pred,
            'y_pred_proba': y_pred_proba, 'acc': acc, 'loss': loss}


# ─────────────────────────────────────────────────────────────────────────────
# 7. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

# ── 7a. Training History ─────────────────────────────────────────────────────
def plot_training_history(history_all: dict, n_phase1: int,
                          save_path: str) -> None:
    """
    Side-by-side accuracy and loss curves for both training phases.
    A vertical dashed line marks where Phase 2 (fine-tuning) begins.
    Shaded regions indicate which phase is active.
    """
    # Merge histories
    train_acc  = (history_all['phase1']['accuracy'] +
                  history_all['phase2']['accuracy'])
    val_acc    = (history_all['phase1']['val_accuracy'] +
                  history_all['phase2']['val_accuracy'])
    train_loss = (history_all['phase1']['loss'] +
                  history_all['phase2']['loss'])
    val_loss   = (history_all['phase1']['val_loss'] +
                  history_all['phase2']['val_loss'])

    total_epochs = len(train_acc)
    epochs = range(1, total_epochs + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('VGG16 Fine-Tuning – Food Recognition Training History',
                 fontsize=15, fontweight='bold', y=1.01)

    phase_split = n_phase1 + 0.5

    for ax, (train_vals, val_vals, ylabel, title) in zip(
        [ax1, ax2],
        [
            (train_acc,  val_acc,  'Accuracy',  'Model Accuracy'),
            (train_loss, val_loss, 'Loss',       'Model Loss'),
        ]
    ):
        # Shaded phase backgrounds
        ax.axvspan(1, phase_split, alpha=0.06, color='royalblue',
                   label='Phase 1: Feature Extraction')
        ax.axvspan(phase_split, total_epochs + 0.5, alpha=0.06,
                   color='darkorange', label='Phase 2: Fine-Tuning')

        # Phase separator
        ax.axvline(x=phase_split, color='dimgray', linestyle='--',
                   linewidth=1.5, label='Fine-tune starts')

        # Curves
        ax.plot(epochs, train_vals, 'b-o', markersize=4,
                linewidth=1.8, label='Train')
        ax.plot(epochs, val_vals,   'r-o', markersize=4,
                linewidth=1.8, label='Validation')

        # Best val marker
        best_fn = np.argmax if 'Accuracy' in title else np.argmin
        best_ep = best_fn(val_vals) + 1
        best_v  = val_vals[best_fn(val_vals)]
        ax.annotate(f'Best: {best_v:.3f}',
                    xy=(best_ep, best_v),
                    xytext=(best_ep + 1, best_v * (0.97 if 'Loss' in title else 1.02)),
                    fontsize=9, color='darkred',
                    arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2))

        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=9, loc='lower right' if 'Accuracy' in title
                                                 else 'upper right')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(0.5, total_epochs + 0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Training history saved → {save_path}")


# ── 7b. Per-Class Accuracy Bar Chart ─────────────────────────────────────────
def plot_per_class_accuracy(y_true, y_pred, class_names: list,
                             save_path: str) -> None:
    """
    Horizontal bar chart showing per-class accuracy.
    Bars are coloured by performance tier (green/orange/red).
    """
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    # Colour by accuracy tier
    colours = ['#2ecc71' if a >= 0.80
               else '#e67e22' if a >= 0.60
               else '#e74c3c'
               for a in per_class_acc]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(class_names, per_class_acc, color=colours,
                   edgecolor='white', height=0.55)

    # Value labels
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{acc:.1%}', va='center', fontsize=11, fontweight='bold')

    ax.set_xlim(0, 1.12)
    ax.set_xlabel('Accuracy', fontsize=12)
    ax.set_title('Per-Class Test Accuracy – Food Recognition', fontsize=14,
                 fontweight='bold')
    ax.axvline(x=np.mean(per_class_acc), color='navy', linestyle='--',
               linewidth=1.5,
               label=f'Mean: {np.mean(per_class_acc):.1%}')
    ax.legend(fontsize=10)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Legend for colour tiers
    patches = [
        mpatches.Patch(color='#2ecc71', label='≥ 80% (Good)'),
        mpatches.Patch(color='#e67e22', label='60–79% (Fair)'),
        mpatches.Patch(color='#e74c3c', label='< 60% (Poor)'),
    ]
    ax.legend(handles=patches, loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Per-class accuracy saved → {save_path}")


# ── 7c. Learning Rate Curve ───────────────────────────────────────────────────
def plot_lr_curve(lr_log: list, n_phase1: int, save_path: str) -> None:
    """
    Plots the learning rate schedule across all epochs, including
    ReduceLROnPlateau drops. Clearly shows the LR drop at Phase 2.
    """
    epochs = range(1, len(lr_log) + 1)
    phase_split = n_phase1 + 0.5

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.axvspan(1, phase_split, alpha=0.07, color='royalblue',
               label='Phase 1: Feature Extraction')
    ax.axvspan(phase_split, len(lr_log) + 0.5, alpha=0.07,
               color='darkorange', label='Phase 2: Fine-Tuning')
    ax.axvline(x=phase_split, color='dimgray', linestyle='--',
               linewidth=1.5, label='Fine-tune starts')

    ax.semilogy(epochs, lr_log, 'm-o', markersize=5,
                linewidth=2, label='Learning Rate')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate (log scale)', fontsize=12)
    ax.set_title('Learning Rate Schedule Across Both Training Phases',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    ax.set_xlim(0.5, len(lr_log) + 0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] LR curve saved → {save_path}")


# ── 7d. Sample Predictions Grid ──────────────────────────────────────────────
def plot_sample_predictions(model: Model, test_gen, cfg: Config,
                             save_path: str, n_samples: int = 10) -> None:
    """
    Shows a grid of test images with true vs predicted labels.
    Green title = correct, Red title = wrong.
    """
    test_gen.reset()
    images, labels = next(iter(test_gen))

    # Inverse preprocess for display (approximate)
    display_imgs = images[:n_samples].copy()
    # Undo VGG16 mean subtraction (ImageNet channel means)
    display_imgs[..., 0] += 103.939
    display_imgs[..., 1] += 116.779
    display_imgs[..., 2] += 123.68
    display_imgs = display_imgs[..., ::-1]   # BGR → RGB
    display_imgs = display_imgs.clip(0, 255).astype(np.uint8)

    preds = model.predict(images[:n_samples], verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    true_classes = np.argmax(labels[:n_samples], axis=1)

    cols = 5
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.5))
    fig.suptitle('Sample Predictions (Green = Correct, Red = Wrong)',
                 fontsize=13, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        if i < n_samples:
            ax.imshow(display_imgs[i])
            pred_name = cfg.CLASS_NAMES[pred_classes[i]]
            true_name = cfg.CLASS_NAMES[true_classes[i]]
            colour = 'green' if pred_classes[i] == true_classes[i] else 'red'
            conf   = preds[i][pred_classes[i]] * 100
            ax.set_title(f'Pred: {pred_name}\nTrue: {true_name} ({conf:.0f}%)',
                         fontsize=9, color=colour, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Sample predictions saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  FOOD RECOGNITION — VGG16 Fine-Tuning Case Study")
    print("="*60)

    # ── Step 1: Dataset ───────────────────────────────────────────────────
    create_synthetic_dataset(
        base_dir=cfg.DATASET_DIR,
        samples_per_split={'train': 200, 'val': 50, 'test': 40},
        img_size=cfg.IMG_SIZE,
    )
    # ↑ To use real Food-101:
    #   kaggle datasets download -d dansbecker/food-101
    #   Or: import tensorflow_datasets as tfds
    #       ds = tfds.load('food101', split='train[:80%]')

    # ── Step 2: Data generators ───────────────────────────────────────────
    train_gen, val_gen, test_gen = build_generators(cfg.DATASET_DIR, cfg)

    # ── Step 3: Train (2-phase) ───────────────────────────────────────────
    model, history_all, lr_log, n_p1 = train_model(train_gen, val_gen, cfg)

    # ── Step 4: Evaluate ─────────────────────────────────────────────────
    results = evaluate_model(model, test_gen, cfg)

    # ── Step 5: Plots ─────────────────────────────────────────────────────
    plot_training_history(
        history_all, n_p1,
        save_path=os.path.join(cfg.OUTPUT_DIR, 'training_history.png')
    )
    plot_per_class_accuracy(
        results['y_true'], results['y_pred'], cfg.CLASS_NAMES,
        save_path=os.path.join(cfg.OUTPUT_DIR, 'per_class_accuracy.png')
    )
    plot_lr_curve(
        lr_log, n_p1,
        save_path=os.path.join(cfg.OUTPUT_DIR, 'learning_rate_curve.png')
    )
    plot_sample_predictions(
        model, test_gen, cfg,
        save_path=os.path.join(cfg.OUTPUT_DIR, 'sample_predictions.png')
    )

    # ── Step 6: Save ─────────────────────────────────────────────────────
    final_path = os.path.join(cfg.OUTPUT_DIR, 'final_model.keras')
    model.save(final_path)
    print(f"\n[Model] Saved → {final_path}")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    print(f"  Test Accuracy : {results['acc']:.4f}")
    print(f"  Test Loss     : {results['loss']:.4f}")
    print(f"\n  Output files in ./{cfg.OUTPUT_DIR}/")
    print("    • best_model.keras")
    print("    • final_model.keras")
    print("    • training_history.png")
    print("    • per_class_accuracy.png")
    print("    • learning_rate_curve.png")
    print("    • sample_predictions.png")


if __name__ == '__main__':
    main()
