"""
Existing system: Enhanced Inception V3 with "Multi-Attention Combination"
re-implemented from Cui, Gao, Leng, Zhang, Quan and Zhao (2019),
"Alzheimer's Disease Diagnosis Using Enhanced Inception Network Based on
Brain Magnetic Resonance Image", IEEE BIBM 2019.

What the paper describes, and how it is implemented here:

1. Pre-processing (Section II-B, Equations 1-3)
   G  = original image, C = histogram-equalised image, O = Otsu mask.
   G0/G1 and C0/C1 keep the pixels of G and C where O = 0 / O = 1.
   OUT = STACK(G, C, G0, G1, C0, C1): six 3-channel images -> 18 channels.
   Input size 192 x 160 (Section III-A).                -> preprocess_cui()

2. Network (Section II-C/D, Tables I-II, Figures 2-4)
   Inception V3 stem and inception blocks, where every inception block gets:
   - spatial attention: two extra 3x3 convolutions on the block input
     ("BASE") produce a single-channel sigmoid heat map the size of the
     block output ("OUT"); OUT is multiplied by it;
   - channel attention: a fully connected layer with sigmoid produces one
     weight per output channel; the channels are multiplied by it.
   Average pooling, then a Softmax classifier.            -> build_existing_model()

Block counts follow the Keras Inception V3 implementation (3 x block A,
grid reduction, 4 x block B, grid reduction, 2 x block C). Details the paper
does not give (filter counts inside the attention branch, optimiser) use
standard Inception V3 values and are documented below.
"""

import os
import sys

import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NUM_CLASSES  # noqa: E402

CUI_HEIGHT, CUI_WIDTH, CUI_CHANNELS = 192, 160, 18
CUI_INPUT_SHAPE = (CUI_HEIGHT, CUI_WIDTH, CUI_CHANNELS)


# --------------------------------------------------------------------------- pre-processing
def histogram_equalise(gray):
    """Classic histogram equalisation of a uint8 greyscale image."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    nz = cdf[cdf > 0]
    if nz.size == 0 or cdf[-1] == nz[0]:
        return gray.copy()
    lut = np.round((cdf - nz[0]) / (cdf[-1] - nz[0]) * 255).clip(0, 255).astype(np.uint8)
    return lut[gray]


def otsu_threshold(gray):
    """Otsu's threshold for a uint8 greyscale image."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256)
    w0 = hist.cumsum()
    w1 = total - w0
    mu0_sum = (hist * levels).cumsum()
    mu_total = mu0_sum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_total * w0 / total - mu0_sum) ** 2 / (w0 * w1 / total)
    between = np.nan_to_num(between)
    return int(np.argmax(between))


def preprocess_cui(image):
    """PIL image or path -> float32 array (192, 160, 18) in [0, 1] (Equations 1-3)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    gray = np.asarray(image.convert("L").resize((CUI_WIDTH, CUI_HEIGHT), Image.BILINEAR), dtype=np.uint8)
    eq = histogram_equalise(gray)
    mask = gray > otsu_threshold(gray)                # O(x, y): 1 = foreground tissue, 0 = background/fluid
    rgb = lambda a: np.repeat(a[..., None], 3, axis=-1)
    g, c = rgb(gray), rgb(eq)
    g0, g1 = rgb(np.where(~mask, gray, 0)), rgb(np.where(mask, gray, 0))
    c0, c1 = rgb(np.where(~mask, eq, 0)), rgb(np.where(mask, eq, 0))
    out = np.concatenate([g, c, g0, g1, c0, c1], axis=-1)   # Equation 3
    return out.astype(np.float32) / 255.0


# --------------------------------------------------------------------------- network
def build_existing_model(num_classes=NUM_CLASSES):
    import keras
    from keras import layers

    def conv_bn(x, filters, kh, kw, strides=1, padding="same"):
        x = layers.Conv2D(filters, (kh, kw), strides=strides, padding=padding, use_bias=False)(x)
        x = layers.BatchNormalization(scale=False)(x)
        return layers.Activation("relu")(x)

    def multi_attention(base, out):
        """Multi-Attention Combination (Figures 3-4): spatial heat map + channel weights."""
        channels = out.shape[-1]
        heat = layers.Conv2D(32, 3, padding="same", activation="relu")(base)
        heat = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(heat)  # (0, 1) heat map
        out = layers.Multiply()([out, heat])                                       # OUT'
        weights = layers.GlobalAveragePooling2D()(out)
        weights = layers.Dense(channels, activation="sigmoid")(weights)           # one weight per channel
        weights = layers.Reshape((1, 1, channels))(weights)
        return layers.Multiply()([out, weights])                                   # OUT''

    def block_a(x, pool_filters):
        b1 = conv_bn(x, 64, 1, 1)
        b5 = conv_bn(conv_bn(x, 48, 1, 1), 64, 5, 5)
        b3 = conv_bn(conv_bn(conv_bn(x, 64, 1, 1), 96, 3, 3), 96, 3, 3)
        bp = conv_bn(layers.AveragePooling2D(3, strides=1, padding="same")(x), pool_filters, 1, 1)
        return multi_attention(x, layers.Concatenate()([b1, b5, b3, bp]))

    def block_b(x, n7):
        b1 = conv_bn(x, 192, 1, 1)
        b7 = conv_bn(conv_bn(conv_bn(x, n7, 1, 1), n7, 1, 7), 192, 7, 1)
        bd = conv_bn(x, n7, 1, 1)
        for kh, kw, f in [(7, 1, n7), (1, 7, n7), (7, 1, n7), (1, 7, 192)]:
            bd = conv_bn(bd, f, kh, kw)
        bp = conv_bn(layers.AveragePooling2D(3, strides=1, padding="same")(x), 192, 1, 1)
        return multi_attention(x, layers.Concatenate()([b1, b7, bd, bp]))

    def block_c(x):
        b1 = conv_bn(x, 320, 1, 1)
        b3 = conv_bn(x, 384, 1, 1)
        b3 = layers.Concatenate()([conv_bn(b3, 384, 1, 3), conv_bn(b3, 384, 3, 1)])
        bd = conv_bn(conv_bn(x, 448, 1, 1), 384, 3, 3)
        bd = layers.Concatenate()([conv_bn(bd, 384, 1, 3), conv_bn(bd, 384, 3, 1)])
        bp = conv_bn(layers.AveragePooling2D(3, strides=1, padding="same")(x), 192, 1, 1)
        return multi_attention(x, layers.Concatenate()([b1, b3, bd, bp]))

    def reduction_a(x):
        b3 = conv_bn(x, 384, 3, 3, strides=2, padding="valid")
        bd = conv_bn(conv_bn(conv_bn(x, 64, 1, 1), 96, 3, 3), 96, 3, 3, strides=2, padding="valid")
        bp = layers.MaxPooling2D(3, strides=2)(x)
        return layers.Concatenate()([b3, bd, bp])

    def reduction_b(x):
        b3 = conv_bn(conv_bn(x, 192, 1, 1), 320, 3, 3, strides=2, padding="valid")
        b7 = conv_bn(x, 192, 1, 1)
        for kh, kw, f in [(1, 7, 192), (7, 1, 192)]:
            b7 = conv_bn(b7, f, kh, kw)
        b7 = conv_bn(b7, 192, 3, 3, strides=2, padding="valid")
        bp = layers.MaxPooling2D(3, strides=2)(x)
        return layers.Concatenate()([b3, b7, bp])

    inputs = keras.Input(shape=CUI_INPUT_SHAPE, name="cui_input")
    # Stem (Table II): 192x160x18 -> ...
    x = conv_bn(inputs, 32, 3, 3, strides=2, padding="valid")
    x = conv_bn(x, 32, 3, 3, padding="valid")
    x = conv_bn(x, 64, 3, 3)
    x = layers.MaxPooling2D(3, strides=2)(x)
    x = conv_bn(x, 80, 1, 1, padding="valid")
    x = conv_bn(x, 192, 3, 3, padding="valid")
    x = layers.MaxPooling2D(3, strides=2)(x)
    # 3 x enhanced block A
    x = block_a(x, 32)
    x = block_a(x, 64)
    x = block_a(x, 64)
    x = reduction_a(x)
    # 4 x enhanced block B
    for n7 in (128, 160, 160, 192):
        x = block_b(x, n7)
    x = reduction_b(x)
    # 2 x enhanced block C
    x = block_c(x)
    x = block_c(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="Enhanced_InceptionV3_Cui2019")


if __name__ == "__main__":
    build_existing_model().summary()
