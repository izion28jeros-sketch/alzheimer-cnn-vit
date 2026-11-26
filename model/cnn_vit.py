"""
Proposed CNN-ViT hybrid model (equations 3.1 - 3.6 of the dissertation).

  3.1  F_cnn  = CNN(x)                     local features from a CNN backbone
  3.2  E_i    = P_i W_e + b                patches of the CNN feature map, linearly embedded
  3.3  Z_0    = E + PE                     plus learned positional embedding
  3.4  Z_l    = MSA(LN(Z_(l-1))) + Z_(l-1) multi-head self-attention block
  3.5  Z_l    = MLP(LN(Z_l)) + Z_l         feed-forward block
  3.6  F_hyb  = F_cnn + F_vit              fusion by addition
       Y_hat  = Softmax(W F_hyb + b)       4-class prediction

Two CNN backbones are supported:
  backbone="resnet50v2"  ResNet50V2 pretrained on ImageNet, fine-tuned (the deployed model,
                         98.70% test accuracy). Input pixels in [0, 1] are rescaled to [-1, 1].
  backbone="scratch"     Compact 3-block CNN trained from random weights (69.55% test accuracy).

The layer names and structure reproduce the saved model exactly, so the trained
weights in models/cnn_vit_alzheimer.keras load into this code.
"""

import os
import sys

import keras
from keras import layers, ops

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    DROPOUT_RATE, INPUT_SHAPE, NUM_CLASSES, NUM_HEADS, NUM_TRANSFORMER_LAYERS, PROJECTION_DIM,
    SCRATCH_FILTERS, SCRATCH_PATCH_SIZE, TRANSFORMER_MLP_UNITS,
)


@keras.saving.register_keras_serializable(package="cnn_vit")
class PatchEmbedding(layers.Layer):
    """Eq. 3.2 + 3.3: split the CNN feature map into patches, project them and add positions.

    With patch_size=1 every spatial position of the feature map is one token
    (7 x 7 ResNet50V2 map -> 49 tokens).
    """

    def __init__(self, patch_size, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.projection_dim = projection_dim
        self.projection = layers.Dense(projection_dim)
        self.position_embedding = None  # created in build() once the token count is known

    def build(self, input_shape):
        h, w, c = input_shape[1], input_shape[2], input_shape[3]
        self.num_patches = (h // self.patch_size) * (w // self.patch_size)
        self.patch_dim = self.patch_size * self.patch_size * c
        self.projection.build((None, self.num_patches, self.patch_dim))
        self.position_embedding = layers.Embedding(input_dim=self.num_patches, output_dim=self.projection_dim)
        self.position_embedding.build((self.num_patches,))
        super().build(input_shape)

    def call(self, feature_map):
        if self.patch_size == 1:
            patches = feature_map
        else:
            patches = ops.image.extract_patches(feature_map, self.patch_size)
        patches = ops.reshape(patches, (-1, self.num_patches, self.patch_dim))
        positions = ops.arange(0, self.num_patches, 1)
        return self.projection(patches) + self.position_embedding(positions)

    def compute_output_shape(self, input_shape):
        h, w = input_shape[1] // self.patch_size, input_shape[2] // self.patch_size
        return (input_shape[0], h * w, self.projection_dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"patch_size": self.patch_size, "projection_dim": self.projection_dim})
        return cfg


def transformer_block(x, idx):
    """Eq. 3.4 and 3.5 (pre-norm encoder block)."""
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.MultiHeadAttention(
        num_heads=NUM_HEADS, key_dim=PROJECTION_DIM // NUM_HEADS, dropout=DROPOUT_RATE
    )(h, h)
    x = layers.Add()([h, x])
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    for units in TRANSFORMER_MLP_UNITS:
        h = layers.Dense(units, activation="gelu")(h)
        h = layers.Dropout(DROPOUT_RATE)(h)
    h = layers.Dense(PROJECTION_DIM)(h)
    return layers.Add()([h, x])


def scratch_backbone(x):
    """Compact CNN trained from random weights: three conv blocks, 224 -> 28."""
    for filters in SCRATCH_FILTERS:
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
    return x


def build_cnn_vit_model(backbone="resnet50v2", pretrained=True, num_classes=NUM_CLASSES):
    """Build the CNN-ViT. Inputs are 224 x 224 x 3 images with pixel values in [0, 1]."""
    inputs = keras.Input(shape=INPUT_SHAPE, name="mri_input")

    if backbone == "resnet50v2":
        x = layers.Rescaling(2.0, offset=-1.0, name="to_minus1_1")(inputs)  # [0,1] -> [-1,1]
        cnn = keras.applications.ResNet50V2(
            include_top=False, weights="imagenet" if pretrained else None, input_shape=INPUT_SHAPE
        )
        feature_map = cnn(x)                                                 # Eq. 3.1: 7x7x2048
        patch_size = 1
    elif backbone == "scratch":
        feature_map = scratch_backbone(inputs)                               # Eq. 3.1: 28x28x128
        patch_size = SCRATCH_PATCH_SIZE
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    tokens = PatchEmbedding(patch_size, PROJECTION_DIM, name="patch_embedding")(feature_map)  # Eq. 3.2-3.3
    for i in range(NUM_TRANSFORMER_LAYERS):                                                    # Eq. 3.4-3.5
        tokens = transformer_block(tokens, i)

    f_cnn = layers.GlobalAveragePooling2D(name="f_cnn_pooled")(feature_map)
    tokens = layers.LayerNormalization(epsilon=1e-6)(tokens)
    f_cnn = layers.Dense(PROJECTION_DIM, name="f_cnn_projection")(f_cnn)
    f_vit = layers.GlobalAveragePooling1D(name="f_vit_pooled")(tokens)

    f_hybrid = layers.Add(name="f_hybrid")([f_cnn, f_vit])                                     # Eq. 3.6
    f_hybrid = layers.LayerNormalization(epsilon=1e-6)(f_hybrid)
    f_hybrid = layers.Dropout(DROPOUT_RATE)(f_hybrid)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(f_hybrid)
    return keras.Model(inputs, outputs, name="CNN_ViT_Alzheimer_Detector")


if __name__ == "__main__":
    build_cnn_vit_model(pretrained=False).summary()
