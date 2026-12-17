import json
import logging
import math
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset, random_split

from config import Config
from model import GestureClassifier
from reporting import write_report

cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INTERRUPTED_WEIGHTS = "gesture_model_interrupted.pth"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"

logger = logging.getLogger("gesture.train")


def create_run_directory():
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.LOG_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def attach_log_handlers(run_dir):
    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = logging.FileHandler(os.path.join(run_dir, "training.log"), encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return [file_handler, console_handler]


def detach_log_handlers(handlers):
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()


def augment(x):
    b = x.size(0)
    dev = x.device

    angle = (torch.rand(b, device=dev) - 0.5) * 2 * math.radians(15)
    scale = 1.0 + (torch.rand(b, device=dev) - 0.5) * 0.3
    tx = (torch.rand(b, device=dev) - 0.5) * 0.2
    ty = (torch.rand(b, device=dev) - 0.5) * 0.2

    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    theta = torch.stack([
        torch.stack([cos, -sin, tx], dim=1),
        torch.stack([sin, cos, ty], dim=1),
    ], dim=1)

    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.4
    brightness = (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.4
    x = x * contrast + brightness
    return x.clamp(-1.0, 1.0)


def load_datasets():
    if not os.path.isdir(cfg.DATASET_DIR) or not os.listdir(cfg.DATASET_DIR):
        raise FileNotFoundError(f"Dataset directory '{cfg.DATASET_DIR}' does not exist or is empty.")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    logger.info("Loading the dataset from disk into memory.")
    full_dataset = datasets.ImageFolder(root=cfg.DATASET_DIR, transform=transform)
    logger.info("Detected classes: %s", full_dataset.class_to_idx)

    images_list = []
    labels_list = []
    temp_loader = DataLoader(full_dataset, batch_size=64, shuffle=False, num_workers=4)
    for imgs, lbls in temp_loader:
        images_list.append(imgs)
        labels_list.append(lbls)

    all_images = torch.cat(images_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    logger.info("Dataset cached in memory. Tensor shape: %s", tuple(all_images.shape))

    counts = torch.bincount(all_labels, minlength=len(full_dataset.classes)).tolist()
    logger.info("Samples per class: %s", ", ".join(f"{c}={n}" for c, n in zip(full_dataset.classes, counts)))

    tensor_dataset = TensorDataset(all_images, all_labels)

    total_size = len(tensor_dataset)
    val_size = int(total_size * cfg.VAL_SPLIT)
    train_size = total_size - val_size

    train_dataset, val_dataset = random_split(
        tensor_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=pin)

    logger.info("Dataset split: total=%d, train=%d, validation=%d", total_size, train_size, val_size)
    return train_loader, val_loader, full_dataset.classes, counts


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            total_loss += criterion(outputs, labels).item() * inputs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def save_checkpoint(model, class_names):
    torch.save(model.state_dict(), cfg.MODEL_WEIGHTS)
    with open(cfg.CLASSES_FILE, "w", encoding="utf-8") as f:
        json.dump(list(class_names), f, ensure_ascii=False, indent=2)


def export_onnx(model):
    model.eval()
    dummy_input = torch.randn(1, 1, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
    try:
        torch.onnx.export(
            model,
            dummy_input,
            cfg.ONNX_MODEL_PATH,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            dynamo=False,
        )
        logger.info("ONNX model exported to '%s'.", cfg.ONNX_MODEL_PATH)
    except Exception as e:
        logger.warning("ONNX export failed and was skipped: %s", e)


def train_network():
    run_dir = create_run_directory()
    handlers = attach_log_handlers(run_dir)
    report_path = os.path.join(run_dir, "training_report.xlsx")

    epoch_records = []
    batch_records = []
    summary = []
    status = "completed"
    message = ""
    started_at = time.time()

    try:
        logger.info("Training started. Device: %s.", device.type.upper())
        logger.info("Run directory: %s", run_dir)
        logger.info("Press Ctrl+C to stop training and save the current weights.")

        try:
            train_loader, val_loader, class_names, class_counts = load_datasets()
        except Exception as e:
            status = "failed"
            logger.error("Dataset loading failed: %s", e)
            return f"[ERROR] Dataset loading failed: {e}"

        model = GestureClassifier(num_classes=len(class_names)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("Model created. Trainable parameters: %s", f"{n_params:,}")

        summary = [
            ("Device", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"),
            ("Classes", ", ".join(class_names)),
            ("Samples per class", ", ".join(str(n) for n in class_counts)),
            ("Train batches per epoch", len(train_loader)),
            ("Trainable parameters", n_params),
            ("Image size", cfg.IMG_SIZE),
            ("Batch size", cfg.BATCH_SIZE),
            ("Max epochs", cfg.EPOCHS),
            ("Initial learning rate", cfg.LR),
            ("Validation split", cfg.VAL_SPLIT),
            ("Early stopping patience", cfg.PATIENCE),
        ]

        best_val_loss = float("inf")
        best_epoch = 0
        epochs_no_improve = 0
        global_step = 0
        saved_any = False
        stop_reason = "Maximum number of epochs reached"
        total_batches = len(train_loader)

        try:
            for epoch in range(1, cfg.EPOCHS + 1):
                epoch_start = time.time()
                model.train()
                running_loss = 0.0
                correct = 0
                total = 0
                lr_now = optimizer.param_groups[0]["lr"]

                logger.debug("Epoch %d/%d started. Learning rate: %.2e", epoch, cfg.EPOCHS, lr_now)

                for batch_idx, (batch_inputs, batch_labels) in enumerate(train_loader, 1):
                    batch_inputs = batch_inputs.to(device, non_blocking=True)
                    batch_labels = batch_labels.to(device, non_blocking=True)

                    batch_inputs = augment(batch_inputs)

                    optimizer.zero_grad()
                    outputs = model(batch_inputs)
                    loss = criterion(outputs, batch_labels)
                    loss.backward()
                    optimizer.step()

                    batch_loss = loss.item()
                    batch_total = batch_labels.size(0)
                    batch_correct = (outputs.argmax(1) == batch_labels).sum().item()
                    batch_acc = batch_correct / batch_total

                    running_loss += batch_loss * batch_total
                    correct += batch_correct
                    total += batch_total
                    global_step += 1

                    batch_records.append({
                        "epoch": epoch,
                        "batch": batch_idx,
                        "step": global_step,
                        "loss": batch_loss,
                        "acc": batch_acc,
                    })
                    logger.debug(
                        "Epoch %d | batch %d/%d | loss %.4f | accuracy %.2f%%",
                        epoch, batch_idx, total_batches, batch_loss, batch_acc * 100,
                    )

                epoch_loss = running_loss / total
                epoch_acc = correct / total

                val_loss = None
                val_acc = None
                stop_now = False

                if epoch % cfg.VAL_INTERVAL == 0 or epoch == 1:
                    val_loss, val_acc = evaluate(model, val_loader, criterion)
                    scheduler.step(val_loss)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_epoch = epoch
                        epochs_no_improve = 0
                        save_checkpoint(model, class_names)
                        saved_any = True
                        logger.info("Validation loss improved. Weights saved to '%s'.", cfg.MODEL_WEIGHTS)
                    else:
                        epochs_no_improve += 1
                        logger.warning(
                            "No improvement in validation loss for %d/%d consecutive checks.",
                            epochs_no_improve, cfg.PATIENCE,
                        )
                        if epochs_no_improve >= cfg.PATIENCE:
                            stop_now = True
                            stop_reason = f"Early stopping: no improvement for {cfg.PATIENCE} consecutive checks"

                duration = time.time() - epoch_start
                epoch_records.append({
                    "epoch": epoch,
                    "lr": lr_now,
                    "train_loss": epoch_loss,
                    "train_acc": epoch_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "duration": duration,
                })

                if val_loss is not None:
                    logger.info(
                        "Epoch %d/%d | lr %.2e | train loss %.4f, acc %.2f%% | val loss %.4f, acc %.2f%% | %.1f s",
                        epoch, cfg.EPOCHS, lr_now, epoch_loss, epoch_acc * 100,
                        val_loss, val_acc * 100, duration,
                    )
                else:
                    logger.info(
                        "Epoch %d/%d | lr %.2e | train loss %.4f, acc %.2f%% | %.1f s",
                        epoch, cfg.EPOCHS, lr_now, epoch_loss, epoch_acc * 100, duration,
                    )

                if stop_now:
                    logger.info("%s.", stop_reason)
                    status = "early_stopping"
                    break

            if saved_any:
                model.load_state_dict(torch.load(cfg.MODEL_WEIGHTS, map_location=device))
            export_onnx(model)

            message = (
                f"[INFO] Training finished ({stop_reason.lower()}). "
                f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}. "
                f"Weights and class list saved."
            )

        except KeyboardInterrupt:
            status = "interrupted"
            stop_reason = "Interrupted by the user"
            torch.save(model.state_dict(), INTERRUPTED_WEIGHTS)
            logger.warning("Training interrupted. Current weights saved to '%s'.", INTERRUPTED_WEIGHTS)
            message = (
                f"[WARNING] Training interrupted. The best weights remain in '{cfg.MODEL_WEIGHTS}', "
                f"the current weights are stored in '{INTERRUPTED_WEIGHTS}'."
            )

        except Exception as e:
            status = "failed"
            stop_reason = f"Error: {e}"
            logger.exception("Training failed.")
            message = f"[ERROR] Training failed: {e}"

        summary += [
            ("Status", status),
            ("Stop reason", stop_reason),
            ("Epochs completed", len(epoch_records)),
            ("Best validation loss", best_val_loss if best_epoch else "n/a"),
            ("Best epoch", best_epoch if best_epoch else "n/a"),
            ("Total training time (s)", round(time.time() - started_at, 1)),
        ]

    except KeyboardInterrupt:
        logger.warning("Training interrupted before the first epoch.")
        message = "[WARNING] Training interrupted before the first epoch."

    except Exception as e:
        logger.exception("Unexpected error during training setup.")
        message = f"[ERROR] Unexpected error during training setup: {e}"

    finally:
        if summary:
            try:
                write_report(report_path, summary, epoch_records, batch_records)
                logger.info("Excel report saved to '%s'.", report_path)
            except Exception as e:
                logger.error("Report generation failed: %s", e)
        detach_log_handlers(handlers)

    if message and os.path.exists(report_path):
        message += f" Report: {report_path}"
    return message
