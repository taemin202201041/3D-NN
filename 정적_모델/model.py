"""seRNN for CLEVRER: object-slot video + question -> one of 23 answers.

    x_t   = [video_t (SLOTS*F) ; question (2V+4)]            question repeated from step 1
    pre_t = x_t K_in + (sum_k a_k h_{t-k}) (W ⊙ M) + b       directed edges: W[i, j] is i -> j
    h_t   = (1-α) h_{t-1} + α act(pre_t)                     α = 1 unless model.leak_alpha is set
    logit = h_T W_out + b_out   (+ -1e9 on answers impossible for the question type if answer_mask)

M is a fixed 0/1 mask on W: all ones (dense), identity (autapse_only), a topology (topology.py:
gateway / bridges) or a pruning mask.
Loss = cross-entropy(task) + spatial penalty on W ⊙ M  (+ coordinate loss for the dynamic model).
Penalty forms (reg.form): dc = γ Σ|W|·D·C (C with ε for stability), c = γ Σ|W|·C (no distance),
d = γ Σ|W|·D, l1 = γ Σ|W|, none.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras

from questions import ALLOWED, N_CLASSES


class SpatialCell(keras.layers.Layer):
    def __init__(self, units, d_in, lags=1, leak_alpha=None, activation="relu", init="orthogonal",
                 seed=0, in_mask=None, **kw):
        super().__init__(**kw)
        self.units, self.d_in, self.lags = units, d_in, lags
        self.leak = leak_alpha
        self.act = keras.activations.get(activation)
        self.init, self.seed = init, seed
        self.in_mask_np = np.ones(units, np.float32) if in_mask is None else in_mask.astype(np.float32)
        self.state_size = [units] * lags
        self.output_size = units

    def build(self, input_shape):
        rec_init = (keras.initializers.Orthogonal(seed=self.seed) if self.init == "orthogonal"
                    else keras.initializers.GlorotUniform(seed=self.seed + 1))
        self.kernel = self.add_weight(shape=(self.d_in, self.units), name="kernel",
                                      initializer=keras.initializers.GlorotUniform(seed=self.seed + 2))
        self.recurrent_kernel = self.add_weight(shape=(self.units, self.units), name="recurrent_kernel",
                                                initializer=rec_init)
        self.bias = self.add_weight(shape=(self.units,), name="bias", initializer="zeros")
        self.rec_mask = self.add_weight(shape=(self.units, self.units), name="rec_mask",
                                        initializer="ones", trainable=False)
        self.in_mask = self.add_weight(shape=(self.units,), name="in_mask", trainable=False,
                                       initializer=keras.initializers.Constant(self.in_mask_np))
        if self.lags > 1:
            a0 = np.zeros(self.lags, np.float32)
            a0[0] = 1.0
            self.lag_w = self.add_weight(shape=(self.lags,), name="lag_weights",
                                         initializer=keras.initializers.Constant(a0))
        self.built = True

    def effective_recurrent(self):
        return self.recurrent_kernel * self.rec_mask

    def call(self, inputs, states, training=None):
        h_prev = states[0]
        mix = h_prev if self.lags == 1 else tf.add_n([self.lag_w[k] * states[k] for k in range(self.lags)])
        pre = (tf.matmul(inputs, self.kernel * self.in_mask[None, :])
               + tf.matmul(mix, self.effective_recurrent()) + self.bias)
        new = self.act(pre)
        h = new if self.leak is None else (1.0 - self.leak) * h_prev + self.leak * new
        return h, [h] + list(states[:-1])


def penalty(w_eff, dist, form: str, gamma: float, eps: float):
    a = tf.abs(w_eff)
    if form == "none" or gamma == 0:
        return tf.constant(0.0)
    if form == "l1":
        return gamma * tf.reduce_sum(a)
    if form == "d":
        return gamma * tf.reduce_sum(a * dist)
    if form in ("dc", "c"):
        inv = tf.linalg.diag(tf.pow(tf.reduce_sum(a, axis=1) + eps, -0.5))
        c = tf.linalg.expm(inv @ a @ inv)
        c = tf.linalg.set_diag(c, tf.zeros(tf.shape(c)[:-1], c.dtype))
        return gamma * tf.reduce_sum(a * c * (dist if form == "dc" else 1.0))  # "c": no distance term
    raise ValueError(f"unknown reg.form {form}")


def communicability_np(abs_w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    from scipy.linalg import expm
    inv = np.diag((abs_w.sum(1) + eps) ** -0.5)
    c = expm(inv @ abs_w @ inv)
    np.fill_diagonal(c, 0.0)
    return c


class SeRNN(keras.Model):
    def __init__(self, cfg: dict, geom, d_video: int, d_q: int, steps: int, seed: int):
        super().__init__()
        m, r = cfg["model"], cfg["reg"]
        self.cfg, self.geom, self.steps = cfg, geom, steps
        geom.attach(self)
        self.form, self.gamma, self.eps = r["form"], float(r["gamma"]), float(r["eps"])
        self.answer_mask = bool(m["answer_mask"])
        in_mask = out_mask = None
        if m["io"] == "restricted":
            ins, outs = geom.io_nodes(m.get("io_nodes", 25))
            in_mask = np.zeros(m["units"], np.float32); in_mask[ins] = 1
            out_mask = np.zeros(m["units"], np.float32); out_mask[outs] = 1
        elif m["io"] != "all":
            raise ValueError(f"unknown model.io {m['io']}")
        self.out_mask = None if out_mask is None else tf.constant(out_mask)
        self.noise = keras.layers.GaussianNoise(m["input_noise"], seed=seed)
        self.cell = SpatialCell(m["units"], d_video + d_q, lags=m["lags"], leak_alpha=m["leak_alpha"],
                                activation=m["activation"], init=m["init"], seed=seed, in_mask=in_mask)
        self.rnn = keras.layers.RNN(self.cell, name="rnn")
        self.readout = keras.layers.Dense(N_CLASSES, name="readout",
                                          kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 3))
        self.allowed = tf.constant(ALLOWED)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.task_tracker = keras.metrics.Mean(name="task_loss")
        self.pen_tracker = keras.metrics.Mean(name="penalty")
        self.acc_tracker = keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        self.ce = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    # ------------------------------------------------------------------ forward
    def call(self, inputs, training=False):
        video, q, grp = inputs
        x = tf.concat([video, tf.repeat(q[:, None, :], tf.shape(video)[1], axis=1)], axis=-1)
        x = self.noise(x, training=training)
        h = self.rnn(x, training=training)
        if self.out_mask is not None:
            h = h * self.out_mask
        logits = self.readout(h)
        if self.answer_mask:
            logits = logits + (tf.gather(self.allowed, grp) - 1.0) * 1e9
        return logits

    def spatial_penalty(self):
        return penalty(self.cell.effective_recurrent(), self.geom.distance(), self.form, self.gamma, self.eps)

    # ------------------------------------------------------------------ training
    @property
    def metrics(self):
        return [self.loss_tracker, self.task_tracker, self.pen_tracker, self.acc_tracker]

    def _update(self, y, logits, task, pen):
        self.loss_tracker.update_state(task + pen)
        self.task_tracker.update_state(task)
        self.pen_tracker.update_state(pen)
        self.acc_tracker.update_state(y, logits)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y = data
        model_vars = self.trainable_variables
        geo_vars = self.geom.variables
        with tf.GradientTape() as tape:
            tape.watch(geo_vars)  # coordinate variables are not Keras-tracked
            logits = self(x, training=True)
            task = self.ce(y, logits)
            pen = self.spatial_penalty()
            loss = task + pen + self.geom.extra_loss()
        grads = tape.gradient(loss, model_vars + geo_vars)
        self.optimizer.apply_gradients(zip(grads[:len(model_vars)], model_vars))
        if geo_vars:
            self.geom.apply_gradients(grads[len(model_vars):])
        return self._update(y, logits, task, pen)

    def test_step(self, data):
        x, y = data
        logits = self(x, training=False)
        return self._update(y, logits, self.ce(y, logits), self.spatial_penalty())

    def predict_step(self, data):
        x = data[0] if isinstance(data, tuple) and len(data) == 2 else data
        return self(x, training=False)
