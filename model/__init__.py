"""Model registry: build or load any of the three models by name."""


def build_model(model_type):
    if model_type == "cnn_vit":
        from model.cnn_vit import build_cnn_vit_model
        return build_cnn_vit_model(backbone="resnet50v2", pretrained=True)
    if model_type == "cnn_vit_scratch":
        from model.cnn_vit import build_cnn_vit_model
        return build_cnn_vit_model(backbone="scratch")
    if model_type == "existing":
        from model.existing_system import build_existing_model
        return build_existing_model()
    raise ValueError(f"Unknown model type: {model_type}")


def input_preprocessor(model_type):
    """Function turning a PIL image or path into the model's input array (float32)."""
    if model_type == "existing":
        from model.existing_system import preprocess_cui
        return preprocess_cui
    from data.preprocessing import preprocess_image
    return lambda img: preprocess_image(img).astype("float32") / 255.0


def load_trained_model(path):
    """Load a saved .keras model (the custom PatchEmbedding layer is registered on import)."""
    import keras
    import model.cnn_vit  # noqa: F401
    return keras.models.load_model(path, compile=False)
