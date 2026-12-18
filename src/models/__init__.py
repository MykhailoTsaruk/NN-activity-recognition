from dataset.transforms import IMAGENET_MEAN, IMAGENET_STD, KINETICS_MEAN, KINETICS_STD, ClipTransform
from models.backbone import ResNet18Backbone
from models.cnn_lstm import CNNLSTM
from models.frame_cnn import FrameCNN
from models.r3d import R3D

MODELS = {
    "frame_cnn": FrameCNN,
    "cnn_lstm": CNNLSTM,
    "r3d": R3D,
}

# Input expected by the pretrained weights of each model: (size, mean, std).
# ResNet18 is ImageNet-pretrained at 224, r3d_18 Kinetics-400-pretrained at 112.
INPUT = {
    "frame_cnn": (224, IMAGENET_MEAN, IMAGENET_STD),
    "cnn_lstm": (224, IMAGENET_MEAN, IMAGENET_STD),
    "r3d": (112, KINETICS_MEAN, KINETICS_STD),
}


def build_model(name: str, num_classes: int, **kwargs):
    """Create a model by name, kwargs go to its constructor (e.g. trainable="none", rnn="gru")."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}, expected one of {tuple(MODELS)}")
    return MODELS[name](num_classes, **kwargs)


def build_transform(name: str, train: bool, **kwargs) -> ClipTransform:
    """ClipTransform with the input size and normalization of the model, kwargs e.g. full_frame=True."""
    size, mean, std = INPUT[name]
    return ClipTransform(size, train, mean, std, **kwargs)


__all__ = ["ResNet18Backbone", "FrameCNN", "CNNLSTM", "R3D", "MODELS", "INPUT", "build_model", "build_transform"]
