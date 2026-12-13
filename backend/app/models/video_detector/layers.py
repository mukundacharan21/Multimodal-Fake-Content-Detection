"""Custom Keras layers of the spatio-temporal video detector.

Copied from the notebook's standalone inference cell (identical to the training cells) with the
same class names, ``register_keras_serializable(package="dfdet")`` registrations, constructor
arguments and ``get_config`` so a ``.keras`` export or ``final.weights.h5`` stays compatible.
"""

from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers


@keras.utils.register_keras_serializable(package="dfdet")
class GlobalStdPooling2D(layers.Layer):
    """Spatial std complements GAP: texture variance survives where the mean does not."""

    def call(self, x):
        s = tf.math.reduce_std(tf.cast(x, tf.float32), axis=[1, 2])
        return tf.cast(s, self.compute_dtype)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])


@keras.utils.register_keras_serializable(package="dfdet")
class TemporalDelta(layers.Layer):
    """e_t - e_{t-1}, zero-padded at t=0 (explicit temporal-difference features)."""

    def call(self, x):
        d = x[:, 1:] - x[:, :-1]
        return tf.concat([tf.zeros_like(x[:, :1]), d], axis=1)

    def compute_output_shape(self, input_shape):
        return input_shape


@keras.utils.register_keras_serializable(package="dfdet")
class AddPositionalEmbedding(layers.Layer):
    def build(self, s):
        self.pos = self.add_weight(name="pos", shape=(1, int(s[1]), int(s[2])), initializer="zeros", trainable=True)
        super().build(s)

    def call(self, x):
        return x + tf.cast(self.pos, x.dtype)

    def compute_output_shape(self, s):
        return s


@keras.utils.register_keras_serializable(package="dfdet")
class AttentionPooling(layers.Layer):
    """Additive attention over time. Returns (pooled, alpha); alpha is per-frame importance."""

    def __init__(self, units: int = 128, **kw):
        super().__init__(**kw)
        self.units = units

    def build(self, input_shape):
        self.proj = layers.Dense(self.units, activation="tanh", name="att_proj")
        self.score = layers.Dense(1, name="att_score")
        super().build(input_shape)

    def call(self, x):
        a = tf.nn.softmax(self.score(self.proj(x)), axis=1)
        pooled = tf.reduce_sum(a * x, axis=1)
        return (pooled, tf.squeeze(a, axis=-1))

    def compute_output_shape(self, s):
        return ((s[0], s[-1]), (s[0], s[1]))

    def get_config(self):
        return {**super().get_config(), "units": self.units}


@keras.utils.register_keras_serializable(package="dfdet")
class BackbonePreprocess(layers.Layer):
    """EfficientNetV2 carries its own Rescaling and expects [0,255]; Xception wants [-1,1]."""

    def __init__(self, input_range: str = "0-255", **kw):
        super().__init__(**kw)
        self.input_range = input_range

    def call(self, x):
        x = tf.cast(x, self.compute_dtype)
        if self.input_range == "-1-1":
            return x / 127.5 - 1.0
        return x

    def get_config(self):
        return {**super().get_config(), "input_range": self.input_range}


@keras.utils.register_keras_serializable(package="dfdet")
class GPUAugment(layers.Layer):
    """Inference stub from the standalone cell (identity). Only inserted when gpu_augment and augment
    are both true, which the standalone cell disables, so the recorded run never builds it."""

    def __init__(self, degrade_scale=0.6, seed=42, **kw):
        kw.setdefault("dtype", "float32")
        super().__init__(**kw)
        self.degrade_scale, self.seed = float(degrade_scale), int(seed)
        self.seed_generator = keras.random.SeedGenerator(self.seed)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(degrade_scale=self.degrade_scale, seed=self.seed)
        return cfg

    def compute_output_shape(self, input_shape):
        return input_shape

    def call(self, x, training=None):
        return x


@keras.utils.register_keras_serializable(package="dfdet")
class FramewiseEncoder(layers.Layer):
    """Apply a multi-output per-frame encoder to [B,T,...] by folding T into the batch."""

    def __init__(self, encoder, frames: int, **kw):
        super().__init__(**kw)
        self.layer = encoder
        self.frames = int(frames)

    def call(self, x):
        flat = tf.reshape(x, [-1] + list(x.shape[2:]))
        outs = self.layer(flat)
        return [tf.reshape(o, [-1, self.frames] + list(o.shape[1:])) for o in outs]

    def get_config(self):
        return {**super().get_config(), "frames": self.frames}


@keras.utils.register_keras_serializable(package="dfdet")
class LocalTemporalInconsistency(layers.Layer):
    """[B,T,h,w,C] -> [B,T,2C]: spatial mean and max of |frame-to-frame change| (first frame = 0)."""

    def __init__(self, snippet: int = 0, **kw):
        super().__init__(**kw)
        self.snippet = int(snippet)

    def get_config(self):
        return {**super().get_config(), "snippet": self.snippet}

    def call(self, m):
        m = tf.cast(m, tf.float32)
        d = tf.abs(m[:, 1:] - m[:, :-1])
        d = tf.pad(d, [[0, 0], [1, 0], [0, 0], [0, 0], [0, 0]])
        if self.snippet > 1:
            Tn = m.shape[1]
            keep = tf.constant([0.0 if t % self.snippet == 0 else 1.0 for t in range(Tn)])
            d = d * tf.reshape(keep, [1, Tn, 1, 1, 1])
        return tf.concat([tf.reduce_mean(d, axis=[2, 3]), tf.reduce_max(d, axis=[2, 3])], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], 2 * input_shape[-1])


@keras.utils.register_keras_serializable(package="dfdet")
class TemporalResidual(layers.Layer):
    """[B,T,H,W,3] -> |frame_t - frame_{t-1}| / scale (general-video mode only)."""

    def __init__(self, snippet: int = 0, scale: float = 32.0, **kw):
        super().__init__(**kw)
        self.snippet, self.scale = (int(snippet), float(scale))

    def get_config(self):
        return {**super().get_config(), "snippet": self.snippet, "scale": self.scale}

    def call(self, x):
        x = tf.cast(x, tf.float32)
        d = tf.abs(x[:, 1:] - x[:, :-1])
        d = tf.pad(d, [[0, 0], [1, 0], [0, 0], [0, 0], [0, 0]])
        Tn = x.shape[1]
        s = max(self.snippet, 1)
        keep = tf.constant([0.0 if t % s == 0 else 1.0 for t in range(Tn)])
        return d * tf.reshape(keep, [1, Tn, 1, 1, 1]) / self.scale

    def compute_output_shape(self, input_shape):
        return input_shape


@keras.utils.register_keras_serializable(package="dfdet")
class TrajectoryGeometry(layers.Layer):
    """[B,T,D] -> [B,T,3]: step length, curvature and relative step length (general-video mode only)."""

    def __init__(self, snippet: int = 0, **kw):
        super().__init__(**kw)
        self.snippet = int(snippet)

    def get_config(self):
        return {**super().get_config(), "snippet": self.snippet}

    def call(self, e):
        e = tf.cast(e, tf.float32)
        Tn = e.shape[1]
        d = e[:, 1:] - e[:, :-1]
        step = tf.norm(d + 1e-08, axis=-1)
        cos = tf.reduce_sum(d[:, 1:] * d[:, :-1], -1) / (step[:, 1:] * step[:, :-1] + 1e-06)
        s = max(self.snippet, 1)
        ok_step = tf.constant([[1.0 if (t + 1) % s != 0 else 0.0 for t in range(Tn - 1)]])
        ok_cos = ok_step[:, 1:] * ok_step[:, :-1]
        step = step * ok_step
        cos = cos * ok_cos
        rel = step / (tf.reduce_sum(step, 1, keepdims=True) / (tf.reduce_sum(ok_step) + 1e-06) + 1e-06)
        step_p = tf.pad(step, [[0, 0], [1, 0]])
        rel_p = tf.pad(rel, [[0, 0], [1, 0]])
        cos_p = tf.pad(cos, [[0, 0], [2, 0]])
        return tf.stack([step_p, cos_p, rel_p], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], 3)
