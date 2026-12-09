"""Command-line entry points for packing and source training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, StratifiedKFold

from . import __version__
from .core_path import core
from .data import build_corpus, class_counts, clip_groups, encode_labels, load_corpus
from .evaluate import evaluate_system, format_report
from .fusion import fuse, fuse_many, select_weights, select_weights_many
from .models import BACKBONES, build_model, parameter_counts
from .train import (
    class_weights,
    fit,
    make_loader,
    predict_with_tta,
    restore,
    train_fixed_with_curve,
)
from .transfer import REGIMES, adapt


def _preprocess(args: argparse.Namespace):
    return core().PreprocessConfig(
        window=args.window,
        seq_len=args.seq_len,
        stride=args.stride,
        wavelet=args.wavelet,
        level=args.level,
        mode=args.mode,
        fps=args.fps,
        interp=args.interp,
        include_va=not args.no_va,
        zeros_as_missing=args.zeros_as_missing,
    )


def _model_config(args: argparse.Namespace):
    return core().ModelConfig(
        backbone=args.backbone,
        d_model=args.d_model,
        n_layers=args.n_layers,
        gru_hidden=args.gru_hidden,
        gru_layers=args.gru_layers,
        dropout=args.dropout,
        attention_heads=args.attention_heads,
        head_dims=tuple(args.head_dims),
    )


def _device(args: argparse.Namespace, backbone: Optional[str] = None) -> torch.device:
    backbone = backbone or getattr(args, "backbone", None)
    requested = args.device
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return device
    if backbone == "bimamba":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "the BiMamba backbone needs CUDA; use --backbone gru_mhap on CPU"
            )
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _add_preprocess(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--wavelet", default="db1")
    parser.add_argument("--level", type=int, default=4)
    parser.add_argument("--mode", choices=("periodization", "symmetric"), default="periodization")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--interp", type=int, default=4)
    parser.add_argument("--no-va", action="store_true", help="use action units only")
    parser.add_argument("--zeros-as-missing", action="store_true")


def pack_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack descriptor CSVs into temporal multiresolution sequences."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--representation",
        choices=("all", "reduced", "none"),
        default="all",
        help="all = cA4+cD4+cD3+cD2+cD1 (353); reduced = cA4+cD3+cD1 (243); none = raw",
    )
    _add_preprocess(parser)
    args = parser.parse_args(argv)

    preprocess = _preprocess(args)
    preprocess.validate()
    corpus = build_corpus(args.data, args.labels, preprocess, args.representation, args.out)
    print(f"sequences: {len(corpus)} | features: {corpus.sequences.shape[2]}")
    print(f"classes: {class_counts(corpus.labels)}")
    print(f"cache: {Path(args.out).resolve()}")
    return 0


def train_source_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train an adult source expert.")
    parser.add_argument("--cache", required=True, help="corpus cache written by wat-pack")
    _add_preprocess(parser)
    parser.add_argument(
        "--classes",
        required=True,
        help="comma-separated class list in label order, e.g. Anger,Disgust,...",
    )
    parser.add_argument("--backbone", choices=BACKBONES, default="gru_mhap")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--final-epochs", type=int, default=0, help="0 = mean best epoch")
    parser.add_argument(
        "--save-folds",
        action="store_true",
        help="save one checkpoint per source fold (needed for fold-ensemble backbones)",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="inverse-frequency CE weights computed on each training fold",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--gru-hidden", type=int, default=48)
    parser.add_argument("--gru-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--head-dims", type=int, nargs=3, default=[128, 64, 32])
    args = parser.parse_args(argv)

    classes = [name.strip() for name in args.classes.split(",") if name.strip()]
    corpus = load_corpus(args.cache)
    targets = encode_labels(corpus.labels, classes)
    device = _device(args)
    model_config = _model_config(args)
    input_dim = int(corpus.sequences.shape[2])
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    core().set_seed(args.seed)
    print(
        f"corpus: {len(corpus)} sequences | features: {input_dim} | classes: {len(classes)}"
    )
    print(f"device: {device} | backbone: {args.backbone}")

    fold_records = []
    best_epochs: List[int] = []
    if args.folds > 1:
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        for fold, (train_index, val_index) in enumerate(splitter.split(corpus.sequences, targets)):
            model = build_model(args.backbone, input_dim, len(classes), model_config).to(device)
            train_loader = make_loader(
                corpus.sequences,
                targets,
                args.batch_size,
                shuffle=True,
                augment=True,
                seed=args.seed + fold,
                indices=train_index,
            )
            val_loader = make_loader(
                corpus.sequences,
                targets,
                args.batch_size,
                shuffle=False,
                augment=False,
                seed=args.seed + fold,
                indices=val_index,
            )
            result = fit(
                model,
                train_loader,
                val_loader,
                device,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                monitor="uar",
                fixed_epochs=False,
                class_weights_tensor=(
                    class_weights(targets[train_index], len(classes))
                    if args.class_weights
                    else None
                ),
            )
            if args.save_folds:
                model.load_state_dict(result.best_state)
                fold_metadata = core().build_metadata(
                    classes,
                    input_dim,
                    _preprocess(args),
                    model_config,
                    extra={
                        "backbone": args.backbone,
                        "representation": Path(args.cache).name,
                        "fold": fold,
                        "version": __version__,
                    },
                )
                core().save_checkpoint(
                    output_dir / f"fold_{fold}.pt", model, fold_metadata
                )
            best_epochs.append(result.best_epoch)
            fold_records.append(
                {
                    "fold": fold,
                    "best_epoch": result.best_epoch,
                    "val_accuracy": result.best_metrics["accuracy"],
                    "val_uar": result.best_metrics["uar"],
                    "val_f1_weighted": result.best_metrics["f1_weighted"],
                }
            )
            print(
                f"fold {fold}: epoch {result.best_epoch} | "
                f"acc {result.best_metrics['accuracy'] * 100:.2f} | "
                f"uar {result.best_metrics['uar']:.4f}"
            )
        final_epochs = args.final_epochs or max(1, int(round(float(np.mean(best_epochs)))))
    else:
        final_epochs = args.final_epochs or args.epochs

    print(f"final training: {final_epochs} fixed epochs on all sequences")
    model = build_model(args.backbone, input_dim, len(classes), model_config).to(device)
    train_loader = make_loader(
        corpus.sequences,
        targets,
        args.batch_size,
        shuffle=True,
        augment=True,
        seed=args.seed,
        indices=None,
    )
    result = fit(
        model,
        train_loader,
        train_loader,
        device,
        epochs=final_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        monitor="uar",
        fixed_epochs=True,
        class_weights_tensor=(
            class_weights(targets, len(classes)) if args.class_weights else None
        ),
    )
    restore(model, result.best_state)
    total_parameters, _ = parameter_counts(model)

    metadata = core().build_metadata(
        classes,
        input_dim,
        _preprocess(args),
        model_config,
        extra={
            "backbone": args.backbone,
            "representation": Path(args.cache).name,
            "version": __version__,
            "source_folds": args.folds,
            "final_epochs": final_epochs,
        },
    )
    checkpoint = output_dir / "model.pt"
    core().save_checkpoint(checkpoint, model, metadata)
    summary = {
        "corpus": str(Path(args.cache).resolve()),
        "n_sequences": len(corpus),
        "input_dim": input_dim,
        "classes": classes,
        "backbone": args.backbone,
        "parameters": total_parameters,
        "fold_records": fold_records,
        "final_epochs": final_epochs,
        "final_train_metrics": result.best_metrics,
        "checkpoint": str(checkpoint.resolve()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"checkpoint: {checkpoint.resolve()}")
    print(f"parameters: {total_parameters:,}")
    return 0


def adapt_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Adapt an adult expert to LIRIS-CSE (head-only or layer unfreezing)."
    )
    parser.add_argument("--source", required=True, help="source expert checkpoint")
    parser.add_argument("--train-cache", required=True, help="LIRIS S1-S10 corpus")
    parser.add_argument("--test-cache", default=None, help="LIRIS S11-S12 corpus")
    parser.add_argument("--out", required=True)
    parser.add_argument("--classes", default="Disgust,Fear,Happiness,Sadness,Surprise")
    parser.add_argument("--regime", choices=REGIMES, default="head_only")
    parser.add_argument("--seeds", default="42,1,2", help="comma-separated seeds")
    parser.add_argument("--folds", type=int, default=5, help="video-grouped CV folds")
    parser.add_argument("--epochs", type=int, default=20, help="fixed CV budget")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="inverse-frequency CE weights, computed on each training fold",
    )
    parser.add_argument(
        "--head-init",
        choices=("random", "transfer"),
        default="random",
        help="transfer copies the source logits for the five target classes",
    )
    parser.add_argument(
        "--frozen-eval",
        action="store_true",
        help="keep the frozen backbone in eval mode (dropout off) during head-only training",
    )
    parser.add_argument(
        "--class-map",
        default="",
        help="Target:Source pairs for the warm-start head, e.g. Frustration:Anger",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    classes = [name.strip() for name in args.classes.split(",") if name.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    class_map = {}
    for pair in args.class_map.split(","):
        if pair.strip():
            target, source = pair.split(":")
            class_map[target.strip()] = source.strip()
    train = load_corpus(args.train_cache)
    targets = encode_labels(train.labels, classes)
    groups = clip_groups(train.files)
    state, metadata = core().load_checkpoint(args.source)
    preprocess, model_config = core().metadata_to_configs(metadata)
    source_classes = list(metadata["classes"])
    backbone = metadata.get("backbone") or metadata.get("model", {}).get("backbone")
    if backbone is None:
        raise ValueError("source checkpoint does not record its backbone")
    input_dim = int(train.sequences.shape[2])
    device = _device(args, backbone)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    core().set_seed(seeds[0])

    def fresh_model():
        model = build_model(backbone, input_dim, len(source_classes), model_config)
        model = adapt(
            state,
            model,
            len(classes),
            args.regime,
            source_classes=source_classes,
            target_classes=classes,
            head_init=args.head_init,
            class_map=class_map,
        )
        return model.to(device)

    probe = fresh_model()
    total_parameters, trainable_parameters = parameter_counts(probe)
    head_only_mode = bool(args.regime == "head_only" and args.frozen_eval)
    print(
        f"source: {args.source} | backbone: {backbone} | regime: {args.regime} | "
        f"head-init: {args.head_init} | class-weights: {args.class_weights} | "
        f"frozen-eval: {head_only_mode} | device: {device}"
    )
    print(
        f"train: {len(train)} sequences, {len(set(groups))} videos | "
        f"params {total_parameters:,} total / {trainable_parameters:,} trainable"
    )

    metadata_out = core().build_metadata(
        classes,
        input_dim,
        preprocess,
        model_config,
        extra={
            "backbone": backbone,
            "regime": args.regime,
            "head_init": args.head_init,
            "class_weights": bool(args.class_weights),
            "frozen_eval": head_only_mode,
            "source": str(Path(args.source).resolve()),
            "train_cache": str(Path(args.train_cache).resolve()),
            "version": __version__,
        },
    )

    n_splits = min(args.folds, len(set(groups)))
    folds = list(
        GroupKFold(n_splits=n_splits).split(train.sequences, targets, groups)
    )
    seed_records = []
    for seed in seeds:
        core().set_seed(seed)
        curves = np.zeros(
            (args.epochs, len(train), len(classes)), dtype=np.float32
        )
        fold_records = []
        for fold, (train_index, val_index) in enumerate(folds):
            model = fresh_model()
            weight = (
                class_weights(targets[train_index], len(classes))
                if args.class_weights
                else None
            )
            curve = train_fixed_with_curve(
                model,
                make_loader(
                    train.sequences,
                    targets,
                    args.batch_size,
                    shuffle=True,
                    augment=True,
                    seed=seed + fold,
                    indices=train_index,
                ),
                make_loader(
                    train.sequences,
                    targets,
                    args.batch_size,
                    shuffle=False,
                    augment=False,
                    seed=seed + fold,
                    indices=val_index,
                ),
                device,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                class_weights_tensor=weight,
                head_only=head_only_mode,
            )
            curves[:, val_index] = curve.probabilities
            fold_best = int(np.argmax([row["val_uar"] for row in curve.history])) + 1
            fold_uar = float(curve.history[fold_best - 1]["val_uar"])
            fold_records.append(
                {
                    "fold": fold,
                    "videos": len(set(groups[val_index])),
                    "best_epoch": fold_best,
                    "val_uar": fold_uar,
                }
            )
        video_uars = []
        for epoch in range(args.epochs):
            video_targets, video_probabilities = _video_oof(
                curves[epoch], targets, groups
            )
            video_uars.append(
                core().compute_metrics(
                    video_targets, video_probabilities.argmax(axis=1)
                )["uar"]
            )
        best_epoch = int(np.argmax(video_uars)) + 1
        print(
            f"seed {seed}: video-OOF best epoch {best_epoch} "
            f"(UAR {video_uars[best_epoch - 1]:.4f})"
        )

        model = fresh_model()
        weight_all = (
            class_weights(targets, len(classes)) if args.class_weights else None
        )
        all_loader = make_loader(
            train.sequences,
            targets,
            args.batch_size,
            shuffle=True,
            augment=True,
            seed=seed,
            indices=None,
        )
        fit(
            model,
            all_loader,
            all_loader,
            device,
            epochs=best_epoch,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            monitor="uar",
            fixed_epochs=True,
            class_weights_tensor=weight_all,
            head_only=head_only_mode,
        )
        checkpoint = output_dir / f"model_seed{seed}.pt"
        core().save_checkpoint(checkpoint, model, metadata_out)
        np.savez_compressed(
            output_dir / f"oof_predictions_seed{seed}.npz",
            probabilities=curves[best_epoch - 1],
            targets=targets,
            clip_ids=groups,
        )

        test_metrics = None
        if args.test_cache:
            test = load_corpus(args.test_cache)
            test_targets = encode_labels(test.labels, classes)
            test_clips = clip_groups(test.files)
            test_probabilities = core().predict_probabilities(
                model, test.sequences, device, args.batch_size
            )
            test_metrics = evaluate_system(
                "adapted", test_probabilities, test_targets, test_clips
            )
            np.savez_compressed(
                output_dir / f"test_predictions_seed{seed}.npz",
                probabilities=test_probabilities,
                targets=test_targets,
                clip_ids=test_clips,
            )
        seed_records.append(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "video_oof_uar": video_uars[best_epoch - 1],
                "fold_records": fold_records,
                "test": test_metrics,
                "checkpoint": str(checkpoint.resolve()),
            }
        )

    summary = {
        "source": str(Path(args.source).resolve()),
        "backbone": backbone,
        "regime": args.regime,
        "head_init": args.head_init,
        "class_weights": bool(args.class_weights),
        "frozen_eval": head_only_mode,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "classes": classes,
        "n_train_sequences": len(train),
        "n_train_videos": len(set(groups)),
        "parameters_total": total_parameters,
        "parameters_trainable": trainable_parameters,
        "seeds": seed_records,
        "aggregate_test": _aggregate_tests(seed_records),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["aggregate_test"], indent=2))
    print(f"checkpoint(s): {output_dir}")
    return 0


def _video_oof(probabilities, targets, groups):
    """Aggregate sequence OOF probabilities into one score per video (soft)."""
    probabilities = np.asarray(probabilities)
    order = list(dict.fromkeys(groups.tolist()))
    video_targets = []
    video_probabilities = []
    for clip in order:
        mask = groups == clip
        video_targets.append(int(targets[mask][0]))
        video_probabilities.append(probabilities[mask].mean(axis=0))
    return np.asarray(video_targets), np.asarray(video_probabilities)


def _aggregate_tests(seed_records) -> dict:
    """Mean and standard deviation of the test metrics across seeds."""
    levels = ("sequence", "video_soft", "video_hard")
    aggregate: dict = {}
    for level in levels:
        per_seed = [
            record["test"][level]
            for record in seed_records
            if record.get("test") is not None
        ]
        if not per_seed:
            continue
        aggregate[level] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in per_seed])),
                "std": float(np.std([row[metric] for row in per_seed])),
            }
            for metric in ("accuracy", "uar", "f1_weighted")
        }
    return aggregate


def evaluate_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a corpus cache.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-cache", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tta", type=int, default=0, help="number of TTA augmentations")
    parser.add_argument("--tta-noise", type=float, default=0.02)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    state, metadata = core().load_checkpoint(args.checkpoint)
    classes = list(metadata["classes"])
    preprocess, model_config = core().metadata_to_configs(metadata)
    backbone = metadata.get("backbone") or metadata.get("model", {}).get("backbone")
    test = load_corpus(args.test_cache)
    targets = encode_labels(test.labels, classes)
    input_dim = int(test.sequences.shape[2])
    if input_dim != int(metadata.get("input_dim", input_dim)):
        raise ValueError(
            f"checkpoint expects {metadata['input_dim']} features, corpus has {input_dim}"
        )
    device = _device(args, backbone)
    model = build_model(backbone, input_dim, len(classes), model_config)
    model.load_state_dict(state)
    model.to(device).eval()
    if args.tta > 0:
        probabilities = predict_with_tta(
            model,
            test.sequences,
            device,
            batch_size=args.batch_size,
            n_augments=args.tta,
            noise_std=args.tta_noise,
        )
    else:
        probabilities = core().predict_probabilities(
            model, test.sequences, device, args.batch_size
        )
    clips = clip_groups(test.files)
    report = evaluate_system("model", probabilities, targets, clips)
    print(format_report([{"name": "model", **report}]))
    if args.out:
        output_dir = Path(args.out)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps(report, indent=2))
        np.savez_compressed(
            output_dir / "predictions.npz",
            probabilities=probabilities,
            targets=targets,
            clip_ids=clips,
        )
    return 0


def ensemble_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit class-specific fusion weights on OOF and evaluate the ensemble."
    )
    parser.add_argument("--mmi-oof", required=True)
    parser.add_argument("--ck-oof", required=True)
    parser.add_argument("--mmi-test", required=True)
    parser.add_argument("--ck-test", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    mmi_oof = np.load(args.mmi_oof, allow_pickle=True)
    ck_oof = np.load(args.ck_oof, allow_pickle=True)
    targets = mmi_oof["targets"]
    clips = mmi_oof["clip_ids"]
    if not np.array_equal(targets, ck_oof["targets"]):
        raise ValueError("the two OOF files disagree on targets")
    if not np.array_equal(clips, ck_oof["clip_ids"]):
        raise ValueError("the two OOF files disagree on clip ids")

    weights_mmi, oof_uar = select_weights(
        mmi_oof["probabilities"], ck_oof["probabilities"], targets, clips
    )
    weights_ck = 1.0 - weights_mmi
    print(f"OOF video-level UAR with selected weights: {oof_uar:.4f}")
    print(f"w_MMI: {np.round(weights_mmi, 2).tolist()}")
    print(f"w_CK : {np.round(weights_ck, 2).tolist()}")

    mmi_test = np.load(args.mmi_test, allow_pickle=True)
    ck_test = np.load(args.ck_test, allow_pickle=True)
    test_targets = mmi_test["targets"]
    test_clips = mmi_test["clip_ids"]
    if not np.array_equal(test_targets, ck_test["targets"]):
        raise ValueError("the two test files disagree on targets")
    fused = fuse(
        mmi_test["probabilities"],
        ck_test["probabilities"],
        weights_mmi,
        weights_ck,
    )
    systems = {
        "mmi": evaluate_system(
            "mmi", mmi_test["probabilities"], test_targets, test_clips
        ),
        "ck": evaluate_system("ck", ck_test["probabilities"], test_targets, test_clips),
        "ensemble": evaluate_system("ensemble", fused, test_targets, test_clips),
    }
    print(
        format_report(
            [{"name": name, **report} for name, report in systems.items()]
        )
    )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        probabilities=fused,
        targets=test_targets,
        clip_ids=test_clips,
    )
    summary = {
        "weights_mmi": weights_mmi.tolist(),
        "weights_ck": weights_ck.tolist(),
        "oof_video_uar": oof_uar,
        "systems": systems,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"written: {output_dir}")
    return 0


def ensemble_many_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit per-emotion weights for K components and evaluate the ensemble."
    )
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--oof", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step", type=float, default=0.25)
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args(argv)
    if not (len(args.names) == len(args.oof) == len(args.test)):
        raise ValueError("names, oof and test must have the same length")

    oof = [np.load(path, allow_pickle=True) for path in args.oof]
    targets = oof[0]["targets"]
    clips = oof[0]["clip_ids"]
    for item in oof[1:]:
        if not np.array_equal(item["targets"], targets):
            raise ValueError("OOF files disagree on targets")
        if not np.array_equal(item["clip_ids"], clips):
            raise ValueError("OOF files disagree on clips")
    probabilities = [item["probabilities"] for item in oof]
    weights, oof_uar = select_weights_many(
        probabilities, targets, clips, step=args.step, passes=args.passes
    )
    print(f"OOF video-level UAR with selected weights: {oof_uar:.4f}")
    for index, name in enumerate(args.names):
        print(f"  w[{name}]: {np.round(weights[index], 2).tolist()}")

    test = [np.load(path, allow_pickle=True) for path in args.test]
    test_targets = test[0]["targets"]
    test_clips = test[0]["clip_ids"]
    fused = fuse_many([item["probabilities"] for item in test], weights)
    systems = {
        name: evaluate_system(name, item["probabilities"], test_targets, test_clips)
        for name, item in zip(args.names, test)
    }
    systems["ensemble"] = evaluate_system("ensemble", fused, test_targets, test_clips)
    print(
        format_report([{"name": name, **report} for name, report in systems.items()])
    )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        probabilities=fused,
        targets=test_targets,
        clip_ids=test_clips,
    )
    summary = {
        "names": args.names,
        "weights": weights.tolist(),
        "oof_video_uar": oof_uar,
        "systems": systems,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"written: {output_dir}")
    return 0


def predict_source_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-shot source predictions on a target corpus with class mapping."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-cache", required=True)
    parser.add_argument("--classes", required=True, help="target class list")
    parser.add_argument("--class-map", default="", help="Target:Source pairs")
    parser.add_argument("--tta", type=int, default=0)
    parser.add_argument("--tta-noise", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    target_classes = [name.strip() for name in args.classes.split(",") if name.strip()]
    class_map = {}
    for pair in args.class_map.split(","):
        if pair.strip():
            target, source = pair.split(":")
            class_map[target.strip()] = source.strip()
    state, metadata = core().load_checkpoint(args.checkpoint)
    source_classes = list(metadata["classes"])
    preprocess, model_config = core().metadata_to_configs(metadata)
    backbone = metadata.get("backbone") or metadata.get("model", {}).get("backbone")
    test = load_corpus(args.test_cache)
    targets = encode_labels(test.labels, target_classes)
    input_dim = int(test.sequences.shape[2])
    device = _device(args, backbone)
    model = build_model(backbone, input_dim, len(source_classes), model_config)
    model.load_state_dict(state)
    model.to(device).eval()
    if args.tta > 0:
        probabilities = predict_with_tta(
            model,
            test.sequences,
            device,
            batch_size=args.batch_size,
            n_augments=args.tta,
            noise_std=args.tta_noise,
        )
    else:
        probabilities = core().predict_probabilities(
            model, test.sequences, device, args.batch_size
        )
    mapped = np.zeros((len(probabilities), len(target_classes)), dtype=np.float64)
    for index, name in enumerate(target_classes):
        spec = class_map.get(name, name)
        source_names = [part.strip() for part in spec.split("+") if part.strip()]
        indices = []
        for source_name in source_names:
            if source_name not in source_classes:
                raise ValueError(f"source class {source_name!r} not in {source_classes}")
            indices.append(source_classes.index(source_name))
        mapped[:, index] = probabilities[:, indices].sum(axis=1)
    mapped = mapped / np.maximum(mapped.sum(axis=1, keepdims=True), 1e-12)
    clips = clip_groups(test.files)
    report = evaluate_system("zero_shot", mapped, targets, clips)
    print(format_report([{"name": "zero_shot", **report}]))
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "predictions.npz",
        probabilities=mapped,
        targets=targets,
        clip_ids=clips,
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return 0
