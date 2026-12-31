"""Accelerated U-Net tile inference engine for RGCode+.

Provides:
- Legacy-compatible Keras/TF `.h5` loading with ``compile=False`` (works on
  TF 2.2 through TF 2.17+ with ``tf-keras`` without deserializing unused
  training losses or optimizer state).
- Mathematically exact empty-tile skipping via memoized ``y_zero`` evaluation:
  all-zero background tiles are NOT zero-filled (Conv2D biases and
  BatchNormalization offsets make ``model(0) != 0``); instead ``y_zero`` is
  evaluated once per ``(H, W)`` tile shape and broadcast to all empty tiles.
- Direct ``@tf.function`` batched inference with optional XLA JIT compilation,
  fixed-shape tail padding (single compilation per tile shape), GPU batch-size
  scaling, and optional ``mixed_float16`` with a ``float32`` output head to
  preserve ``threshold=0.99`` cell-count parity.
- Full CPU compatibility (exact ``y_zero`` tile skipping also speeds up CPU
  inference proportionally to background fraction).
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import tensorflow as tf


def _get_keras_load_model():
    """Return a Keras ``load_model`` function compatible with legacy TF 2.2 .h5 files."""
    try:
        import tf_keras  # type: ignore

        return tf_keras.models.load_model
    except ImportError:
        return tf.keras.models.load_model


def load_unet_model(model_path: str):
    """Load an RGCode+ U-Net ``.h5`` model for inference without training state.

    Passing ``compile=False`` avoids loading unused training losses/metrics
    (``dice_coef``, ``dice_p_bce``, ``true_positive_rate``, ``euc_dist_keras``)
    and legacy optimizer state, ensuring compatibility across TF 2.2–2.17+.
    """
    load_model_fn = _get_keras_load_model()
    return load_model_fn(model_path, compile=False)


def _env_flag(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _build_mixed_precision_model(fp32_model):
    """Clone a loaded U-Net into ``mixed_float16`` while keeping the output head ``float32``.

    Keeping the final ``Conv2D`` projection and output ``Activation`` (sigmoid)
    in ``float32`` prevents FP16 quantization around ``threshold=0.99`` from
    flipping borderline RGC soma pixels.
    """
    try:
        config = fp32_model.get_config()
        layers_cfg = config.get("layers")
        if not isinstance(layers_cfg, list) or not layers_cfg:
            return fp32_model

        # Find the last Conv2D layer so it and any trailing output activation
        # remain in float32.
        last_conv_idx = len(layers_cfg) - 1
        for idx in range(len(layers_cfg) - 1, -1, -1):
            cls_name = layers_cfg[idx].get("class_name", "")
            if "Conv2D" in cls_name and "Transpose" not in cls_name:
                last_conv_idx = idx
                break

        for idx, layer_cfg in enumerate(layers_cfg):
            cls_name = layer_cfg.get("class_name", "")
            cfg = layer_cfg.get("config", {})
            if cls_name == "InputLayer" or idx >= last_conv_idx:
                cfg["dtype"] = "float32"
            else:
                cfg["dtype"] = {
                    "module": "keras.mixed_precision",
                    "class_name": "Policy",
                    "config": {"name": "mixed_float16"},
                    "registered_name": None,
                }

        mp_model = type(fp32_model).from_config(config)
        mp_model.set_weights(fp32_model.get_weights())
        return mp_model
    except Exception as exc:  # pragma: no cover - defensive fallback
        warnings.warn(
            f"Mixed-precision U-Net conversion failed ({exc}); falling back to float32.",
            RuntimeWarning,
            stacklevel=2,
        )
        return fp32_model


class UnetInferenceEngine:
    """High-throughput batched U-Net tile inference engine with exact ``y_zero`` skipping."""

    def __init__(
        self,
        model,
        *,
        skip_empty: Optional[bool] = None,
        use_xla: Optional[bool] = None,
        precision: Optional[str] = None,
        auto_batch: Optional[bool] = None,
    ):
        self.fp32_model = model
        self.has_gpu = bool(tf.config.list_physical_devices("GPU"))

        self.skip_empty = (
            _env_flag("RGCODE_SKIP_EMPTY", True) if skip_empty is None else bool(skip_empty)
        )
        self.use_xla = (
            _env_flag("RGCODE_USE_XLA", False) if use_xla is None else bool(use_xla)
        )
        self.auto_batch = (
            _env_flag("RGCODE_AUTO_BATCH", self.has_gpu)
            if auto_batch is None
            else bool(auto_batch)
        )

        raw_prec = (
            os.environ.get("RGCODE_PRECISION", "fp32") if precision is None else precision
        )
        self.precision = raw_prec.strip().lower()
        if self.precision in ("fp16", "mixed_float16", "mixed") and self.has_gpu:
            self.active_model = _build_mixed_precision_model(model)
            self.precision = "mixed_float16"
        else:
            self.active_model = model
            self.precision = "fp32"

        self._compiled_fns: Dict[Tuple[Optional[int], int, int], object] = {}
        self._y_zero_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._last_stats: Dict[str, int] = {}

    def _resolve_batch_size(self, requested_batch_size: int, tile_h: int, tile_w: int) -> int:
        env_bs = os.environ.get("RGCODE_BATCH_SIZE")
        if env_bs:
            return max(1, int(env_bs))
        bs = max(1, int(requested_batch_size))
        if not (self.has_gpu and self.auto_batch):
            return bs
        # Scale legacy CPU/2020-GPU default batch sizes up to saturate modern GPUs
        # while respecting explicitly larger caller-provided batch sizes.
        pixels = tile_h * tile_w
        if pixels <= 128 * 128 and bs == 32:
            return 128
        if pixels >= 512 * 512 and bs == 4:
            return 16
        return bs

    def _get_step_fn(self, batch_size: Optional[int], tile_h: int, tile_w: int):
        # When XLA is enabled we compile a static batch_size signature to avoid
        # repeated XLA compilations. Without XLA, a dynamic batch dimension
        # (None) compiles once for all batch sizes with zero tail-padding waste.
        sig_bs = batch_size if self.use_xla else None
        key = (sig_bs, tile_h, tile_w)
        fn = self._compiled_fns.get(key)
        if fn is None:
            model = self.active_model
            sig = [tf.TensorSpec(shape=(sig_bs, tile_h, tile_w, 1), dtype=tf.float32)]

            @tf.function(input_signature=sig, jit_compile=self.use_xla)
            def _step(x):
                return tf.cast(model(x, training=False), tf.float32)

            fn = _step
            self._compiled_fns[key] = fn
        return fn

    def _run_dynamic(self, batch_arr: np.ndarray) -> np.ndarray:
        """Fallback unpadded call used on CPU or when XLA is disabled on a partial tail."""
        x = tf.convert_to_tensor(batch_arr, dtype=tf.float32)
        out = self.active_model(x, training=False)
        return tf.cast(out, tf.float32).numpy()

    def get_y_zero(self, tile_h: int, tile_w: int) -> np.ndarray:
        """Evaluate and memoize ``model(zeros_tile)`` once per ``(tile_h, tile_w)``."""
        key = (tile_h, tile_w)
        y_zero = self._y_zero_cache.get(key)
        if y_zero is None:
            zeros = tf.zeros((1, tile_h, tile_w, 1), dtype=tf.float32)
            out = tf.cast(self.active_model(zeros, training=False), tf.float32).numpy()
            y_zero = np.ascontiguousarray(out[0, :, :, 0], dtype=np.float32)
            self._y_zero_cache[key] = y_zero
        return y_zero

    def predict_tiles(self, blocks: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Predict probability maps for an array of 2D tiles ``(N, H, W)`` or ``(N, H, W, 1)``.

        Returns a contiguous ``float32`` array of shape ``(N, H, W)`` (or ``(H, W)``
        if ``N == 1``, matching legacy ``model.predict(...).squeeze()``).
        """
        if blocks.ndim == 4 and blocks.shape[-1] == 1:
            blocks_3d = blocks[..., 0]
        elif blocks.ndim == 3:
            blocks_3d = blocks
        else:
            raise ValueError(f"Expected blocks of shape (N, H, W) or (N, H, W, 1), got {blocks.shape}")

        num_tiles, tile_h, tile_w = blocks_3d.shape
        if num_tiles == 0:
            self._last_stats = {"total_tiles": 0, "active_tiles": 0, "skipped_tiles": 0}
            return np.empty((0, tile_h, tile_w), dtype=np.float32)

        preds = np.empty((num_tiles, tile_h, tile_w), dtype=np.float32)

        if self.skip_empty:
            non_empty_mask = np.any(blocks_3d, axis=(1, 2))
            num_active = int(np.count_nonzero(non_empty_mask))
        else:
            non_empty_mask = None
            num_active = num_tiles

        num_skipped = num_tiles - num_active
        self._last_stats = {
            "total_tiles": num_tiles,
            "active_tiles": num_active,
            "skipped_tiles": num_skipped,
        }

        if num_skipped > 0:
            y_zero = self.get_y_zero(tile_h, tile_w)
            if num_active == 0:
                preds[:] = y_zero
                return preds[0] if num_tiles == 1 else preds
            preds[~non_empty_mask] = y_zero

        eff_bs = self._resolve_batch_size(batch_size, tile_h, tile_w)
        # Avoid shrinking eff_bs when XLA is enabled so the compiled signature
        # cache stays bounded across varying active tile counts on CPU.
        if not self.has_gpu and not self.use_xla:
            eff_bs = min(eff_bs, num_active)

        step_fn = self._get_step_fn(eff_bs, tile_h, tile_w)
        buf_n = eff_bs if (self.has_gpu and self.use_xla) else min(eff_bs, num_active)
        batch_buf = np.zeros((buf_n, tile_h, tile_w, 1), dtype=np.float32)

        all_active = num_skipped == 0
        active_idx = None if all_active else np.flatnonzero(non_empty_mask)

        for start in range(0, num_active, eff_bs):
            end = min(start + eff_bs, num_active)
            actual_n = end - start

            if all_active:
                batch_view = blocks_3d[start:end]
                if actual_n == eff_bs or not self.use_xla:
                    x_np = np.ascontiguousarray(batch_view, dtype=np.float32)[..., np.newaxis]
                    out = step_fn(tf.convert_to_tensor(x_np, dtype=tf.float32)).numpy()
                    preds[start:end] = out[:, :, :, 0]
                elif self.has_gpu:
                    batch_buf[:actual_n, :, :, 0] = batch_view
                    out = step_fn(tf.convert_to_tensor(batch_buf, dtype=tf.float32)).numpy()
                    preds[start:end] = out[:actual_n, :, :, 0]
                else:
                    x_np = np.ascontiguousarray(batch_view, dtype=np.float32)[..., np.newaxis]
                    out = self._run_dynamic(x_np)
                    preds[start:end] = out[:, :, :, 0]
            else:
                batch_indices = active_idx[start:end]
                np.take(blocks_3d, batch_indices, axis=0, out=batch_buf[:actual_n, :, :, 0])
                if actual_n == eff_bs:
                    out = step_fn(tf.convert_to_tensor(batch_buf, dtype=tf.float32)).numpy()
                    preds[batch_indices] = out[:, :, :, 0]
                elif not self.use_xla:
                    out = step_fn(tf.convert_to_tensor(batch_buf[:actual_n], dtype=tf.float32)).numpy()
                    preds[batch_indices] = out[:, :, :, 0]
                elif self.has_gpu:
                    out = step_fn(tf.convert_to_tensor(batch_buf, dtype=tf.float32)).numpy()
                    preds[batch_indices] = out[:actual_n, :, :, 0]
                else:
                    out = self._run_dynamic(batch_buf[:actual_n])
                    preds[batch_indices] = out[:, :, :, 0]

        return preds[0] if num_tiles == 1 else preds
