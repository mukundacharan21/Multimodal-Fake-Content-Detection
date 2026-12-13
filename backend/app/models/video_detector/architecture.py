"""Model construction for the spatio-temporal video detector.

``build_frame_encoder`` and ``build_model`` are the notebook's standalone-inference versions
(which equal the training versions plus the optional, disabled GPUAugment stub). Layer names and
creation order are unchanged; Keras ``.weights.h5`` loading depends on them.

    frames [B,16,224,224,3]
      -> FramewiseEncoder(EfficientNetV2B0 -> GAP + GlobalStd + mid-block GAP -> Dense 512 -> LN)
      -> e [B,T,512]  (+ tim_proj 1x1 conv map for local temporal inconsistency)
      -> aux per-frame head (Dense 1)                           -> frame logits [B,T]
      -> concat(e, delta(e), local_temporal_fc) -> frame dropout -> BiGRU(256)
      -> AttentionPooling(128) -> LN -> Dropout -> Dense 1       -> video logit [B,1], alpha [B,T]
"""

from __future__ import annotations

import logging

import keras
import tensorflow as tf
from keras import layers

from .layers import (
    AddPositionalEmbedding,
    AttentionPooling,
    BackbonePreprocess,
    FramewiseEncoder,
    GlobalStdPooling2D,
    GPUAugment,
    LocalTemporalInconsistency,
    TemporalDelta,
    TemporalResidual,
    TrajectoryGeometry,
)

log = logging.getLogger(__name__)

BACKBONES = {
    "EfficientNetV2B0": (keras.applications.EfficientNetV2B0, "0-255"),
    "EfficientNetV2B1": (keras.applications.EfficientNetV2B1, "0-255"),
    "EfficientNetV2B2": (keras.applications.EfficientNetV2B2, "0-255"),
    "EfficientNetV2S": (keras.applications.EfficientNetV2S, "0-255"),
    "EfficientNetB0": (keras.applications.EfficientNetB0, "0-255"),
    "EfficientNetB4": (keras.applications.EfficientNetB4, "0-255"),
    "Xception": (keras.applications.Xception, "-1-1"),
    "MobileNetV3Small": (keras.applications.MobileNetV3Small, "0-255"),
    "MobileNetV3Large": (keras.applications.MobileNetV3Large, "0-255"),
}


def find_mid_block(base: keras.Model, size: int, stride: int = 8):
    """Last 4-D feature map at 1/stride resolution (texture-rich, pre-semantic)."""
    target = max(1, size // stride)
    found = None
    for lyr in base.layers:
        try:
            shp = lyr.output.shape
        except Exception:                
            continue
        if len(shp) == 4 and shp[1] == target and (shp[-1] is not None):
            found = lyr
    return found


def build_residual_cnn(cfg):
    inp = keras.Input((cfg.image_size, cfg.image_size, 3))
    x = inp
    for i, ch in enumerate((16, 32, cfg.residual_channels)):
        x = layers.Conv2D(ch, 3, strides=2, padding="same", use_bias=False, name=f"res_conv{i}")(x)
        x = layers.BatchNormalization(name=f"res_bn{i}")(x)
        x = layers.Activation("gelu")(x)
    pooled = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    return keras.Model(inp, layers.LayerNormalization(name="res_ln")(pooled), name="residual_cnn")


def build_frame_encoder(cfg):
    if cfg.backbone not in BACKBONES:
        raise KeyError(f"unknown backbone {cfg.backbone!r}; known: {list(BACKBONES)}")
    ctor, rng_ = BACKBONES[cfg.backbone]
    inp = keras.Input((cfg.image_size, cfg.image_size, 3), name="frame_in")
    x = BackbonePreprocess(rng_, name="preprocess")(inp)
    base = ctor(include_top=False, weights="imagenet" if cfg.pretrained else None, input_tensor=x)
    f_out = base.output
    feats = []
    if cfg.use_mid_block_tap:
        mid = find_mid_block(base, cfg.image_size)
        if mid is not None:
            feats.append(layers.GlobalAveragePooling2D(name="mid_gap")(mid.output))
            log.info("mid-block tap: '%s' %s", mid.name, tuple(mid.output.shape[1:]))
        else:
            log.info("mid-block tap: no 1/8-resolution map found; continuing without it")
    feats.append(layers.GlobalAveragePooling2D(name="gap")(f_out))
    if cfg.use_std_pooling:
        feats.append(GlobalStdPooling2D(name="gstd")(f_out))
    v = layers.Concatenate(name="pool_concat")(feats) if len(feats) > 1 else feats[0]
    v = layers.Dense(cfg.embedding_dim, activation="gelu", name="embed")(v)
    v = layers.LayerNormalization(name="embed_ln")(v)
    if cfg.use_local_temporal:
        m = layers.Conv2D(cfg.local_temporal_channels, 1, name="tim_proj")(f_out)
        m = layers.LayerNormalization(name="tim_norm")(m)
        return keras.Model(inp, [v, m], name="frame_encoder"), base
    return keras.Model(inp, v, name="frame_encoder"), base


def build_model(cfg):
    """Returns (train_model, infer_model, backbone). infer_model outputs [video_logit, frame_logits, alpha]."""
    frames = keras.Input((cfg.frames_per_video, cfg.image_size, cfg.image_size, 3), name="frames")
    encoder, base = build_frame_encoder(cfg)
    x_in = (GPUAugment(cfg.aug_degrade_scale, cfg.seed, name="gpu_augment")(frames)
            if getattr(cfg, "gpu_augment", False) and getattr(cfg, "augment", False) else frames)
    if cfg.use_local_temporal:
        e, fmap = FramewiseEncoder(encoder, cfg.frames_per_video, name="td_encoder")(x_in)
    else:
        fmap = None
        e = layers.TimeDistributed(encoder, name="td_encoder")(x_in)
    fl = layers.TimeDistributed(layers.Dense(1, dtype="float32"), name="td_frame_head")(e)
    frame_logits = layers.Reshape((cfg.frames_per_video,), dtype="float32", name="frame")(fl)
    parts = [e]
    if cfg.use_delta_features:
        parts.append(TemporalDelta(name="delta")(e))
    if fmap is not None:
        lt = LocalTemporalInconsistency(snippet=cfg.frames_per_segment if cfg.domain == "general" else 0,
                                        name="local_temporal")(fmap)
        parts.append(layers.Dense(cfg.embedding_dim // 2, activation="gelu", name="local_temporal_fc")(lt))
    if cfg.use_trajectory_geometry:
        tg = TrajectoryGeometry(snippet=cfg.frames_per_segment, name="trajectory")(e)
        parts.append(layers.Dense(cfg.embedding_dim // 4, activation="gelu", name="trajectory_fc")(tg))
    if cfg.use_residual_branch:
        res = TemporalResidual(snippet=cfg.frames_per_segment, name="temporal_residual")(x_in)
        parts.append(layers.TimeDistributed(build_residual_cnn(cfg), name="res_td")(res))
    seq = layers.Concatenate(axis=-1, name="with_delta")(parts) if len(parts) > 1 else e
    if cfg.frame_dropout > 0:
        seq = layers.Dropout(cfg.frame_dropout, noise_shape=(None, cfg.frames_per_video, 1),
                             name="frame_dropout")(seq)
    if cfg.temporal_head == "gru":
        rnn = layers.GRU(cfg.temporal_units, return_sequences=True, name="gru")
        h = layers.Bidirectional(rnn, name="bigru")(seq) if cfg.bidirectional else rnn(seq)
    elif cfg.temporal_head == "transformer":
        h = layers.Dense(cfg.temporal_units, name="tx_in")(seq)
        h = AddPositionalEmbedding(name="pos")(h)
        for i in range(2):
            a = layers.MultiHeadAttention(4, cfg.temporal_units // 4, name=f"mha{i}")(h, h)
            h = layers.LayerNormalization(name=f"ln{i}a")(h + a)
            ff = layers.Dense(cfg.temporal_units * 2, activation="gelu")(h)
            h = layers.LayerNormalization(name=f"ln{i}b")(h + layers.Dense(cfg.temporal_units)(ff))
    else:
        h = seq
    if cfg.use_attention_pooling:
        pooled, alpha = AttentionPooling(128, name="att_pool")(h)
    else:
        pooled = layers.GlobalAveragePooling1D(name="avg_pool")(h)
        alpha = layers.Lambda(lambda t: tf.ones_like(t[:, :, 0]) / float(cfg.frames_per_video),
                              name="uniform_alpha")(h)
    z = layers.LayerNormalization(name="head_ln")(pooled)
    z = layers.Dropout(cfg.dropout, name="head_do")(z)
    video_logit = layers.Dense(1, dtype="float32", name="video")(z)
    train_model = keras.Model(frames, {"video": video_logit, "frame": frame_logits}, name=f"dfdet_{cfg.backbone}")
    infer_model = keras.Model(
        frames,
        [video_logit, frame_logits, layers.Activation("linear", dtype="float32", name="alpha")(alpha)],
        name="dfdet_infer",
    )
    return train_model, infer_model, base
