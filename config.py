import os

DEFAULTS = {
    "dataset_dir": "dataset",
    "log_dir": "logs",
    "model_weights": "gesture_model.pth",
    "onnx_model_path": "gesture_model.onnx",
    "classes_file": "classes.json",
    "img_size": 160,
    "batch_size": 64,
    "epochs": 40,
    "lr": 0.0001,
    "val_split": 0.15,
    "val_interval": 5,
    "patience": 3,
    "num_classes": 6,
}


class Config:

    def __init__(
        self,
        dataset_dir=DEFAULTS["dataset_dir"],
        log_dir=DEFAULTS["log_dir"],
        model_weights=DEFAULTS["model_weights"],
        onnx_model_path=DEFAULTS["onnx_model_path"],
        classes_file=DEFAULTS["classes_file"],
        img_size=DEFAULTS["img_size"],
        batch_size=DEFAULTS["batch_size"],
        epochs=DEFAULTS["epochs"],
        lr=DEFAULTS["lr"],
        num_classes=None,
        val_split=DEFAULTS["val_split"],
        val_interval=DEFAULTS["val_interval"],
        patience=DEFAULTS["patience"],
    ):
        self._dataset_dir = dataset_dir
        self._log_dir = log_dir
        self._model_weights = model_weights
        self._onnx_model_path = onnx_model_path
        self._classes_file = classes_file
        self._img_size = img_size
        self._batch_size = batch_size
        self._epochs = epochs
        self._lr = lr
        self._val_split = val_split
        self._val_interval = val_interval
        self._patience = patience
        self._num_classes = num_classes

        if num_classes is None:
            if isinstance(dataset_dir, str) and os.path.isdir(dataset_dir):
                subdirs = [
                    d for d in os.listdir(dataset_dir)
                    if os.path.isdir(os.path.join(dataset_dir, d))
                ]
                self._num_classes = max(len(subdirs), 2)
            else:
                self._num_classes = DEFAULTS["num_classes"]

        self._validate_and_fix()

    @staticmethod
    def _report(name, value, requirement, fallback):
        print(
            f"[CONFIG] Invalid value for '{name}': {value!r} ({requirement}). "
            f"The default value is used instead: {fallback!r}."
        )

    def _validate_and_fix(self):
        if (
            not isinstance(self._img_size, int)
            or self._img_size <= 0
            or self._img_size % 32 != 0
        ):
            self._report("img_size", self._img_size,
                         "a positive integer divisible by 32 is required",
                         DEFAULTS["img_size"])
            self._img_size = DEFAULTS["img_size"]

        if not isinstance(self._batch_size, int) or self._batch_size <= 0:
            self._report("batch_size", self._batch_size,
                         "a positive integer is required",
                         DEFAULTS["batch_size"])
            self._batch_size = DEFAULTS["batch_size"]

        if not isinstance(self._epochs, int) or self._epochs <= 0:
            self._report("epochs", self._epochs,
                         "a positive integer is required",
                         DEFAULTS["epochs"])
            self._epochs = DEFAULTS["epochs"]

        if (
            not isinstance(self._lr, (int, float))
            or self._lr <= 0
            or self._lr > 1.0
        ):
            self._report("lr", self._lr,
                         "a number in the range (0, 1] is required",
                         DEFAULTS["lr"])
            self._lr = float(DEFAULTS["lr"])

        if (
            not isinstance(self._val_split, (int, float))
            or not 0.0 < self._val_split < 1.0
        ):
            self._report("val_split", self._val_split,
                         "a number in the range (0, 1) is required",
                         DEFAULTS["val_split"])
            self._val_split = DEFAULTS["val_split"]

        if not isinstance(self._num_classes, int) or self._num_classes <= 1:
            self._report("num_classes", self._num_classes,
                         "at least two classes are required",
                         DEFAULTS["num_classes"])
            self._num_classes = DEFAULTS["num_classes"]

        if not isinstance(self._patience, int) or self._patience <= 0:
            self._report("patience", self._patience,
                         "a positive integer is required",
                         DEFAULTS["patience"])
            self._patience = DEFAULTS["patience"]

        if not isinstance(self._val_interval, int) or self._val_interval <= 0:
            self._report("val_interval", self._val_interval,
                         "a positive integer is required",
                         DEFAULTS["val_interval"])
            self._val_interval = DEFAULTS["val_interval"]

        for name in (
            "dataset_dir",
            "log_dir",
            "model_weights",
            "onnx_model_path",
            "classes_file",
        ):
            value = getattr(self, f"_{name}")
            if not isinstance(value, str) or not value.strip():
                self._report(name, value, "a non-empty string is required",
                             DEFAULTS[name])
                setattr(self, f"_{name}", DEFAULTS[name])

    @property
    def DATASET_DIR(self):
        return self._dataset_dir

    @property
    def LOG_DIR(self):
        return self._log_dir

    @property
    def MODEL_WEIGHTS(self):
        return self._model_weights

    @property
    def ONNX_MODEL_PATH(self):
        return self._onnx_model_path

    @property
    def CLASSES_FILE(self):
        return self._classes_file

    @property
    def IMG_SIZE(self):
        return self._img_size

    @property
    def BATCH_SIZE(self):
        return self._batch_size

    @property
    def EPOCHS(self):
        return self._epochs

    @property
    def LR(self):
        return self._lr

    @property
    def NUM_CLASSES(self):
        return self._num_classes

    @property
    def VAL_SPLIT(self):
        return self._val_split

    @property
    def VAL_INTERVAL(self):
        return self._val_interval

    @property
    def PATIENCE(self):
        return self._patience
