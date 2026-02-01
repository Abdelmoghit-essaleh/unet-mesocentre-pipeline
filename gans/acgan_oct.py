# -*- coding: utf-8 -*-
# ================================================================
# Conditional GAN (Hinge Loss) + Spectral Normalization in D
# + Auxiliary Classifier (ACGAN-like)
#
# BUT DU SCRIPT (très important à comprendre) :
#   1) Le Générateur G apprend à produire des images réalistes.
#   2) Le Discriminateur D apprend :
#        - à distinguer real vs fake (tête "score" pour hinge loss)
#        - à prédire la classe (tête "class_probs" softmax) -> conditionnement
#
# Pourquoi "ACGAN-like" ?
#   - Parce que D a une tête auxiliaire de classification, comme ACGAN.
#   - La loss adversariale ici est hinge (pas BCE) : c'est une variante moderne.
#
# Données attendues :
#   DATA_DIR/
#     CNV/
#     DME/
#     DRUSEN/
#     Normal/
#
# IMPORTANT :
#   - On évite de hardcoder CLASS_NAMES -> on lit ds.class_names (robuste)
#   - On log seulement 1 step sur LOG_EVERY pour éviter un CSV énorme
#   - On ne trace que des graphes réellement utiles pour diagnostiquer un GAN
# ================================================================

import os
import csv
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif pour le mésocentre
import matplotlib.pyplot as plt

print("TF:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

# ================================================================
# 0) Arguments CLI (pour portabilité)
# ================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='ACGAN Training for OCT Images')
    
    # Chemins
    parser.add_argument('--data_dir', type=str, required=True, 
                        help='Path to dataset directory (with class subfolders)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Path to output directory (samples, logs)')
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Path to model directory (checkpoints)')
    
    # Hyperparamètres
    parser.add_argument('--img_size', type=int, default=256,
                        help='Image size (default: 256)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of epochs (default: 200)')
    parser.add_argument('--latent_dim', type=int, default=128,
                        help='Latent dimension (default: 128)')
    
    # Optimizers
    parser.add_argument('--lr_g', type=float, default=1e-4,
                        help='Generator learning rate (default: 1e-4)')
    parser.add_argument('--lr_d', type=float, default=2e-4,
                        help='Discriminator learning rate (default: 2e-4)')
    
    # Classification auxiliaire
    parser.add_argument('--lambda_cls_g', type=float, default=0.3,
                        help='Weight for G classification loss (default: 0.3)')
    parser.add_argument('--lambda_cls_d_real', type=float, default=0.3,
                        help='Weight for D classification loss on real (default: 0.3)')
    parser.add_argument('--lambda_cls_d_fake', type=float, default=0.0,
                        help='Weight for D classification loss on fake (default: 0.0)')
    
    # Logging
    parser.add_argument('--log_every', type=int, default=10,
                        help='Log every N steps (default: 10)')
    parser.add_argument('--smooth_w', type=int, default=200,
                        help='Moving average window (default: 200)')
    parser.add_argument('--reset_log', action='store_true',
                        help='Reset log file if exists')
    
    # Autres
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--n_d', type=int, default=1,
                        help='Number of D updates per batch (default: 1)')
    
    return parser.parse_args()

args = parse_args()

# ================================================================
# 1) Configuration
# ================================================================
DATA_DIR   = args.data_dir
OUTPUT_DIR = args.output_dir
MODEL_DIR  = args.model_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)

LOG_CSV = os.path.join(OUTPUT_DIR, "train_logs.csv")

# Seed pour reproductibilité
SEED = args.seed
tf.random.set_seed(SEED)
np.random.seed(SEED)

# Images
IMG_SIZE  = args.img_size
CHANNELS  = 1
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, CHANNELS)

# Latent
LATENT_DIM = args.latent_dim

# Entraînement
BATCH_SIZE = args.batch_size
EPOCHS     = args.epochs

# Optimizers
LR_G = args.lr_g
LR_D = args.lr_d
BETA1, BETA2 = 0.0, 0.9

# D updates
N_D = args.n_d

# Classification auxiliaire
LAMBDA_CLS_G      = args.lambda_cls_g
LAMBDA_CLS_D_REAL = args.lambda_cls_d_real
LAMBDA_CLS_D_FAKE = args.lambda_cls_d_fake

# Logging
LOG_EVERY = args.log_every
SMOOTH_W  = args.smooth_w
RESET_LOG = args.reset_log

print(f"\n{'='*60}")
print(f"Configuration:")
print(f"  DATA_DIR:   {DATA_DIR}")
print(f"  OUTPUT_DIR: {OUTPUT_DIR}")
print(f"  MODEL_DIR:  {MODEL_DIR}")
print(f"  IMG_SIZE:   {IMG_SIZE}")
print(f"  BATCH_SIZE: {BATCH_SIZE}")
print(f"  EPOCHS:     {EPOCHS}")
print(f"  LR_G:       {LR_G}, LR_D: {LR_D}")
print(f"{'='*60}\n")

# ================================================================
# 2) Dataset loader (avec gestion du padding)
# ================================================================
# Lecture robuste des classes depuis le répertoire
CLASS_NAMES = sorted([d for d in tf.io.gfile.listdir(DATA_DIR)
                      if tf.io.gfile.isdir(os.path.join(DATA_DIR, d))])
NUM_CLASSES = len(CLASS_NAMES)

# Table de lookup pour convertir nom de classe -> ID
table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(
        keys=tf.constant(CLASS_NAMES),
        values=tf.constant(list(range(NUM_CLASSES)), dtype=tf.int32),
    ),
    default_value=-1
)

def decode_pad_mask(path):
    """
    Charge une image, la normalise, et crée un masque pour le padding.
    Utilise resize_with_pad pour gérer les images de tailles différentes.
    """
    # Label depuis le dossier parent
    parts = tf.strings.split(path, os.sep)
    class_name = parts[-2]
    label = table.lookup(class_name)

    # Lecture et décodage de l'image
    img_bytes = tf.io.read_file(path)
    img = tf.image.decode_image(img_bytes, channels=1, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0..1]
    img = img * 2.0 - 1.0  # [-1..1] pour correspondre à tanh

    # Création du masque (1 = vraie image, 0 = padding)
    h = tf.shape(img)[0]
    w = tf.shape(img)[1]
    mask = tf.ones((h, w, 1), tf.float32)

    # Resize avec padding pour atteindre IMG_SIZE x IMG_SIZE
    img  = tf.image.resize_with_pad(img,  IMG_SIZE, IMG_SIZE, method="bilinear", antialias=True)
    mask = tf.image.resize_with_pad(mask, IMG_SIZE, IMG_SIZE, method="nearest")
    mask = tf.clip_by_value(mask, 0.0, 1.0)

    return img, mask, label

def make_dataset(data_dir):
    """
    Crée le dataset TensorFlow avec images, masques et labels.
    """
    files = tf.data.Dataset.list_files(os.path.join(data_dir, "*", "*"), shuffle=True, seed=SEED)
    ds = files.map(decode_pad_mask, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    return ds

ds = make_dataset(DATA_DIR)

print("Classes:", CLASS_NAMES)
print("NUM_CLASSES:", NUM_CLASSES)

# ================================================================
# 3) Spectral Normalization (SN)
# ================================================================
# Intuition simple :
#   - D peut devenir trop "violent" (trop confiant, gradients instables)
#   - SN contraint la plus grande valeur singulière des poids
#   - ça stabilise l'entraînement (notamment hinge/WGAN-like)
#
# Implémentation :
#   - on approxime sigma_max(W) avec power iteration (u,v)
#   - on utilise W_sn = W / sigma pour le forward uniquement
#   - on ne fait PAS kernel.assign(W_sn) -> on garde des gradients corrects

class SNDense(layers.Dense):
    def __init__(self, units, power_iterations=1, **kwargs):
        super().__init__(units, **kwargs)
        self.power_iterations = power_iterations

    def build(self, input_shape):
        super().build(input_shape)
        self.u = self.add_weight(
            shape=(1, self.kernel.shape[-1]),
            initializer=tf.random_normal_initializer(),
            trainable=False,
            name="sn_u"
        )

    def compute_spectral_norm(self):
        w = tf.reshape(self.kernel, [-1, self.kernel.shape[-1]])
        u = self.u
        for _ in range(self.power_iterations):
            v = tf.linalg.l2_normalize(tf.matmul(u, w, transpose_b=True))
            u = tf.linalg.l2_normalize(tf.matmul(v, w))
        self.u.assign(u)
        sigma = tf.matmul(tf.matmul(v, w), u, transpose_b=True)
        w_sn = w / sigma
        return tf.reshape(w_sn, self.kernel.shape)

    def call(self, inputs):
        w_sn = self.compute_spectral_norm()
        outputs = tf.linalg.matmul(inputs, w_sn)
        if self.use_bias:
            outputs = tf.nn.bias_add(outputs, self.bias)
        if self.activation is not None:
            outputs = self.activation(outputs)
        return outputs

class SNConv2D(layers.Conv2D):
    def __init__(self, filters, kernel_size, power_iterations=1, **kwargs):
        super().__init__(filters, kernel_size, **kwargs)
        self.power_iterations = power_iterations

    def build(self, input_shape):
        super().build(input_shape)
        self.u = self.add_weight(
            shape=(1, self.kernel.shape[-1]),
            initializer=tf.random_normal_initializer(),
            trainable=False,
            name="sn_u"
        )

    def compute_spectral_norm(self):
        w = tf.reshape(self.kernel, [-1, self.kernel.shape[-1]])
        u = self.u
        for _ in range(self.power_iterations):
            v = tf.linalg.l2_normalize(tf.matmul(u, w, transpose_b=True))
            u = tf.linalg.l2_normalize(tf.matmul(v, w))
        self.u.assign(u)
        sigma = tf.matmul(tf.matmul(v, w), u, transpose_b=True)
        w_sn = w / sigma
        return tf.reshape(w_sn, self.kernel.shape)

    def call(self, inputs):
        w_sn = self.compute_spectral_norm()
        outputs = tf.nn.conv2d(
            inputs, w_sn,
            strides=[1, *self.strides, 1],
            padding=self.padding.upper(),
            dilations=[1, *self.dilation_rate, 1],
        )
        if self.use_bias:
            outputs = tf.nn.bias_add(outputs, self.bias)
        if self.activation is not None:
            outputs = self.activation(outputs)
        return outputs

# ================================================================
# 4) Modèles (G et D)
# ================================================================
def make_generator(img_size, latent_dim, num_classes):
    """
    G(z, y) -> image [-1..1]
    Conditionnement simple :
      - Embedding(y) -> vecteur
      - concat(z, emb(y))
    """
    z = layers.Input(shape=(latent_dim,), name="z")
    y = layers.Input(shape=(1,), dtype="int32", name="label")

    emb = layers.Embedding(num_classes, 64, name="emb")(y)
    emb = layers.Flatten()(emb)

    x = layers.Concatenate()([z, emb])

    x = layers.Dense(8 * 8 * 256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Reshape((8, 8, 256))(x)

    # Upsampling progressif: 8->16->32->64->128
    # Si IMG_SIZE=256, ajouter une couche de plus
    filters_list = [256, 128, 64, 32]
    if img_size == 256:
        filters_list.append(16)
    
    for filters in filters_list:
        x = layers.UpSampling2D()(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)

    out = layers.Conv2D(CHANNELS, 3, padding="same", activation="tanh")(x)
    return Model([z, y], out, name="G")

def make_discriminator(img_shape, num_classes):
    """
    D(x) -> (score, class_probs)
      - score : réel (pas sigmoid) pour hinge
      - class_probs : softmax (ACGAN-like)
    """
    img = layers.Input(shape=img_shape, name="img")

    if img_shape[0] == 128:
        # Pour 128x128
        x = SNConv2D(64, 4, strides=2, padding="same")(img)   # 128->64
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(128, 4, strides=2, padding="same")(x)    # 64->32
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(256, 4, strides=2, padding="same")(x)    # 32->16
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(512, 4, strides=2, padding="same")(x)    # 16->8
        x = layers.LeakyReLU(0.2)(x)
    
    elif img_shape[0] == 256:
        # Pour 256x256
        x = SNConv2D(32, 4, strides=2, padding="same")(img)   # 256->128
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(64, 4, strides=2, padding="same")(x)     # 128->64
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(128, 4, strides=2, padding="same")(x)    # 64->32
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(256, 4, strides=2, padding="same")(x)    # 32->16
        x = layers.LeakyReLU(0.2)(x)

        x = SNConv2D(512, 4, strides=2, padding="same")(x)    # 16->8
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)

    score = SNDense(1, name="score")(x)
    cls   = SNDense(num_classes, name="class_logits")(x)
    cls   = layers.Softmax(name="class_probs")(cls)

    return Model(img, [score, cls], name="D")

G = make_generator(IMG_SIZE, LATENT_DIM, NUM_CLASSES)
D = make_discriminator(IMG_SHAPE, NUM_CLASSES)

print("\n" + "="*60)
print("Generator Summary:")
print("="*60)
G.summary()

print("\n" + "="*60)
print("Discriminator Summary:")
print("="*60)
D.summary()

# ================================================================
# 5) Losses (Hinge + classification)
# ================================================================
# Hinge intuition:
#   - D veut: score_real >= 1 et score_fake <= -1
#   - G veut: augmenter score_fake (pour "tromper" D)
#
# D:
#   relu(1 - D(real)) + relu(1 + D(fake))
# G:
#   -mean(D(fake))

ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)

def d_hinge_loss(real_scores, fake_scores):
    return tf.reduce_mean(tf.nn.relu(1.0 - real_scores)) + tf.reduce_mean(tf.nn.relu(1.0 + fake_scores))

def g_hinge_loss(fake_scores):
    return -tf.reduce_mean(fake_scores)

g_opt = tf.keras.optimizers.Adam(LR_G, beta_1=BETA1, beta_2=BETA2)
d_opt = tf.keras.optimizers.Adam(LR_D, beta_1=BETA1, beta_2=BETA2)

# ================================================================
# 6) Train steps (tf.function = accélération)
# ================================================================
@tf.function
def apply_padding_fill_random(img, mask):
    """
    Remplit les zones de padding avec une valeur aléatoire grise
    pour éviter que D apprenne à reconnaître le padding noir.
    """
    fill_value = tf.random.uniform([], -1.0, -0.7)
    fill = tf.ones_like(img) * fill_value
    return img * mask + fill * (1.0 - mask)

@tf.function
def train_d_step(real_imgs, real_masks, real_labels):
    """
    1) On génère un batch fake:
       - z ~ N(0,1)
       - fake_labels ~ Uniform(0..NUM_CLASSES-1)
       - fake_imgs = G(z, fake_labels)

    2) D calcule:
       - score_real, class_real
       - score_fake, class_fake

    3) Loss:
       - adversarial hinge
       - + classification sur REAL (important)
       - + classification sur FAKE (optionnel, souvent 0)

    4) Update D
    """
    bsz = tf.shape(real_imgs)[0]
    z = tf.random.normal([bsz, LATENT_DIM])

    fake_labels = tf.random.uniform([bsz, 1], 0, NUM_CLASSES, dtype=tf.int32)
    fake_imgs = G([z, fake_labels], training=True)

    # REAL : neutralise le padding avec remplissage aléatoire
    real_in = apply_padding_fill_random(real_imgs, real_masks)

    # FAKE : pas de padding imposé
    fake_in = fake_imgs

    with tf.GradientTape() as tape:
        real_score, real_cls = D(real_in, training=True)
        fake_score, fake_cls = D(fake_in, training=True)

        d_adv = d_hinge_loss(real_score, fake_score)

        d_cls_real = ce(real_labels, real_cls)
        d_cls_fake = ce(tf.squeeze(fake_labels, axis=1), fake_cls)

        d_loss = d_adv + LAMBDA_CLS_D_REAL * d_cls_real + LAMBDA_CLS_D_FAKE * d_cls_fake

    grads = tape.gradient(d_loss, D.trainable_variables)
    d_opt.apply_gradients(zip(grads, D.trainable_variables))

    acc_real = tf.reduce_mean(
        tf.cast(tf.equal(tf.argmax(real_cls, axis=1, output_type=tf.int32), real_labels), tf.float32)
    )

    return d_adv, d_cls_real, tf.reduce_mean(real_score), tf.reduce_mean(fake_score), acc_real

@tf.function
def train_g_step(bsz):
    """
    1) On sample z + labels
    2) fake_imgs = G(z, labels)
    3) D(fake_imgs) -> fake_score, fake_cls
    4) Loss:
       - g_adv = -mean(fake_score)
       - g_cls = CE(labels, fake_cls)
    5) Update G
    """
    z = tf.random.normal([bsz, LATENT_DIM])
    labels = tf.random.uniform([bsz, 1], 0, NUM_CLASSES, dtype=tf.int32)

    with tf.GradientTape() as tape:
        fake_imgs = G([z, labels], training=True)
        fake_score, fake_cls = D(fake_imgs, training=True)

        g_adv = g_hinge_loss(fake_score)
        g_cls = ce(tf.squeeze(labels, axis=1), fake_cls)
        g_loss = g_adv + LAMBDA_CLS_G * g_cls

    grads = tape.gradient(g_loss, G.trainable_variables)
    g_opt.apply_gradients(zip(grads, G.trainable_variables))
    return g_adv, g_cls

# ================================================================
# 7) Samples (grille avec vecteurs latents fixes)
# ================================================================
# Vecteurs latents fixes pour visualisation cohérente entre epochs
N_PER_CLASS = 4
FIXED_Z = tf.random.normal([NUM_CLASSES * N_PER_CLASS, LATENT_DIM])
FIXED_LABELS = tf.reshape(
    tf.repeat(tf.range(NUM_CLASSES, dtype=tf.int32), repeats=N_PER_CLASS),
    (-1, 1)
)

def save_grid(epoch, n_per_class=4):
    """
    Génère une grille stable pour voir la progression visuelle.
    Utilise des vecteurs latents FIXES pour comparer les epochs.
    C'est CRUCIAL : les courbes GAN peuvent mentir, l'œil non.
    """
    z = FIXED_Z
    labels = FIXED_LABELS

    imgs = G([z, labels], training=False)
    imgs = (imgs + 1.0) / 2.0

    fig, axes = plt.subplots(NUM_CLASSES, n_per_class, figsize=(n_per_class * 2, NUM_CLASSES * 2))
    k = 0
    for c in range(NUM_CLASSES):
        for j in range(n_per_class):
            if NUM_CLASSES == 1:
                ax = axes[j]
            else:
                ax = axes[c, j]
            ax.imshow(imgs[k, :, :, 0], cmap="gray")
            ax.set_title(CLASS_NAMES[c], fontsize=8)
            ax.axis("off")
            k += 1

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"samples_epoch_{epoch:03d}.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")

# ================================================================
# 8) Logger CSV (propre, minimal, utile)
# ================================================================
class CSVLoggerGAN:
    """
    On log des métriques DIAGNOSTIQUES.
    On ne log pas d_loss/g_loss totaux (souvent moins interprétables).
    """
    def __init__(self, csv_path, reset=False):
        self.csv_path = csv_path
        self.header = [
            "step", "epoch",
            "d_adv", "d_cls_real",
            "g_adv", "g_cls",
            "score_real_mean", "score_fake_mean", "score_gap",
            "acc_real"
        ]

        if reset and os.path.exists(self.csv_path):
            os.remove(self.csv_path)

        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(self.header)

    def log(self, step, epoch,
            d_adv, d_cls_real,
            g_adv, g_cls,
            score_real_mean, score_fake_mean,
            acc_real):

        score_gap = float(score_real_mean - score_fake_mean)

        row = [
            int(step), int(epoch),
            float(d_adv), float(d_cls_real),
            float(g_adv), float(g_cls),
            float(score_real_mean), float(score_fake_mean), float(score_gap),
            float(acc_real)
        ]
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

logger = CSVLoggerGAN(LOG_CSV, reset=RESET_LOG)

# ================================================================
# 9) Plots (UNIQUEMENT utiles)
# ================================================================
def moving_average(x, w):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < w:
        return np.full_like(x, np.nan)
    out = np.convolve(x, np.ones(w, dtype=np.float32) / w, mode="valid")
    pad = np.full((w - 1,), np.nan, dtype=np.float32)
    return np.concatenate([pad, out], axis=0)

def load_csv(csv_path):
    keys = [
        "step", "epoch",
        "d_adv", "d_cls_real",
        "g_adv", "g_cls",
        "score_real_mean", "score_fake_mean", "score_gap",
        "acc_real"
    ]
    data = {k: [] for k in keys}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            for k in keys:
                data[k].append(float(r[k]))
    for k in data:
        data[k] = np.asarray(data[k], dtype=np.float32)
    return data

def plot_logs(csv_path, out_dir, smooth_w):
    """
    Graphes utiles pour comprendre si l'entraînement est sain:

    1) score_real_mean vs score_fake_mean
    2) score_gap
    3) d_adv & g_adv
    4) acc_real (qualité de la tête auxiliaire sur REAL)
    5) d_cls_real & g_cls (conditionnement)
    """
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found, skipping plots")
        return
    
    os.makedirs(out_dir, exist_ok=True)
    data = load_csv(csv_path)
    steps = data["step"]

    sm = {k: moving_average(v, smooth_w) for k, v in data.items() if k not in ["step", "epoch"]}

    def savefig(name):
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, name), dpi=150)
        plt.close()

    # 1) Scores
    plt.figure(figsize=(8,4))
    plt.plot(steps, data["score_real_mean"], alpha=0.3, label="score_real (raw)")
    plt.plot(steps, data["score_fake_mean"], alpha=0.3, label="score_fake (raw)")
    plt.plot(steps, sm["score_real_mean"], label=f"score_real (MA{smooth_w})", linewidth=2)
    plt.plot(steps, sm["score_fake_mean"], label=f"score_fake (MA{smooth_w})", linewidth=2)
    plt.axhline(1.0, linestyle="--", color="gray", alpha=0.5)
    plt.axhline(-1.0, linestyle="--", color="gray", alpha=0.5)
    plt.title("D scores (hinge)")
    plt.xlabel("step"); plt.ylabel("score")
    plt.legend()
    savefig(f"plot_scores_ma{smooth_w}.png")

    # 2) Gap
    plt.figure(figsize=(8,4))
    plt.plot(steps, data["score_gap"], alpha=0.3, label="score_gap (raw)")
    plt.plot(steps, sm["score_gap"], label=f"score_gap (MA{smooth_w})", linewidth=2)
    plt.axhline(0.0, linestyle="--", color="gray", alpha=0.5)
    plt.title("score_gap = score_real_mean - score_fake_mean")
    plt.xlabel("step"); plt.ylabel("gap")
    plt.legend()
    savefig(f"plot_score_gap_ma{smooth_w}.png")

    # 3) Adv losses
    plt.figure(figsize=(8,4))
    plt.plot(steps, data["d_adv"], alpha=0.3, label="d_adv (raw)")
    plt.plot(steps, sm["d_adv"], label=f"d_adv (MA{smooth_w})", linewidth=2)
    plt.plot(steps, data["g_adv"], alpha=0.3, label="g_adv (raw)")
    plt.plot(steps, sm["g_adv"], label=f"g_adv (MA{smooth_w})", linewidth=2)
    plt.title("Adversarial losses (hinge)")
    plt.xlabel("step"); plt.ylabel("loss")
    plt.legend()
    savefig(f"plot_adv_losses_ma{smooth_w}.png")

    # 4) Accuracy sur REAL
    plt.figure(figsize=(8,4))
    plt.plot(steps, data["acc_real"], alpha=0.3, label="acc_real (raw)")
    plt.plot(steps, sm["acc_real"], label=f"acc_real (MA{smooth_w})", linewidth=2)
    plt.ylim(0, 1.0)
    plt.title("Aux classifier accuracy on REAL")
    plt.xlabel("step"); plt.ylabel("accuracy")
    plt.legend()
    savefig(f"plot_acc_real_ma{smooth_w}.png")

    # 5) Losses de classe
    plt.figure(figsize=(8,4))
    plt.plot(steps, data["d_cls_real"], alpha=0.3, label="d_cls_real (raw)")
    plt.plot(steps, sm["d_cls_real"], label=f"d_cls_real (MA{smooth_w})", linewidth=2)
    plt.plot(steps, data["g_cls"], alpha=0.3, label="g_cls (raw)")
    plt.plot(steps, sm["g_cls"], label=f"g_cls (MA{smooth_w})", linewidth=2)
    plt.title("Class losses (conditioning)")
    plt.xlabel("step"); plt.ylabel("CE loss")
    plt.legend()
    savefig(f"plot_cls_losses_ma{smooth_w}.png")

    print("✅ Plots saved in:", out_dir)

# ================================================================
# 10) Training loop
# ================================================================
print("\n" + "="*60)
print("Starting training...")
print("="*60 + "\n")

step = 0

for epoch in range(1, EPOCHS + 1):
    print(f"\n========== Epoch {epoch}/{EPOCHS} ==========")

    # métriques moyennes pour affichage "par epoch"
    d_adv_m      = tf.keras.metrics.Mean()
    d_cls_real_m = tf.keras.metrics.Mean()
    g_adv_m      = tf.keras.metrics.Mean()
    g_cls_m      = tf.keras.metrics.Mean()
    acc_m        = tf.keras.metrics.Mean()
    gap_m        = tf.keras.metrics.Mean()

    for real_imgs, real_masks, real_labels in ds:

        # 1) Update D
        for _ in range(N_D):
            d_adv, d_cls_real, rmean, fmean, acc_real = train_d_step(real_imgs, real_masks, real_labels)

        # 2) Update G (2 fois pour "rattraper" si D est trop fort)
        bsz = tf.shape(real_imgs)[0]
        g_adv1, g_cls1 = train_g_step(bsz)
        g_adv2, g_cls2 = train_g_step(bsz)
        g_adv = 0.5 * (g_adv1 + g_adv2)
        g_cls = 0.5 * (g_cls1 + g_cls2)

        # update métriques epoch
        d_adv_m.update_state(d_adv)
        d_cls_real_m.update_state(d_cls_real)
        g_adv_m.update_state(g_adv)
        g_cls_m.update_state(g_cls)
        acc_m.update_state(acc_real)
        gap_m.update_state(rmean - fmean)

        # log CSV tous les LOG_EVERY
        if (step % LOG_EVERY) == 0:
            logger.log(
                step=step, epoch=epoch,
                d_adv=float(d_adv),
                d_cls_real=float(d_cls_real),
                g_adv=float(g_adv),
                g_cls=float(g_cls),
                score_real_mean=float(rmean),
                score_fake_mean=float(fmean),
                acc_real=float(acc_real)
            )

        step += 1

        # print console périodique
        if step % 50 == 0:
            print(
                f"  step {step:5d} | "
                f"d_adv={d_adv_m.result():.3f}  d_cls_real={d_cls_real_m.result():.3f}  "
                f"g_adv={g_adv_m.result():.3f}  g_cls={g_cls_m.result():.3f}  "
                f"acc_real={acc_m.result():.3f}  gap={gap_m.result():.3f}"
            )

    # Visuel par epoch
    save_grid(epoch, n_per_class=4)

    # Checkpoints par epoch (utile si ça part en vrille après un bon epoch)
    G.save(os.path.join(MODEL_DIR, f"generator_epoch_{epoch:03d}.keras"))
    #D.save(os.path.join(MODEL_DIR, f"discriminator_epoch_{epoch:03d}.keras"))  # Commenté pour économiser l'espace
    print(f"  Saved models: epoch {epoch:03d}")

# Plots finaux
print("\n" + "="*60)
print("Generating final plots...")
print("="*60)
plot_logs(LOG_CSV, OUTPUT_DIR, smooth_w=SMOOTH_W)

print("\n" + "="*60)
print("Training completed!")
print(f"  Models saved in: {MODEL_DIR}")
print(f"  Outputs saved in: {OUTPUT_DIR}")
print("="*60 + "\n")