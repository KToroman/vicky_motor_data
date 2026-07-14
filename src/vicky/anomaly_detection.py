import argparse
import json
import os
import pathlib
import typing

import cattrs
import keras
import numpy as np
import numpy.typing as npt
import tensorflow as tf
import tqdm

try:
    import keras_hub
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
    keras_hub = None  # type: ignore[assignment]
    _KERAS_HUB_IMPORT_ERROR = exc

from vicky.config import *

type TrainSequence = npt.NDArray
type EvalSequence = npt.NDArray[np.float32]


def build_model(options: TransformerOptions) -> keras.Model:
    if keras_hub is None:
        raise ImportError(
            "keras_hub is required for anomaly detection transformer model. "
        ) from _KERAS_HUB_IMPORT_ERROR

    # Create a single transformer decoder layer.
    maxlen = options.max_sequence_length
    mod_input = keras.Input(shape=(options.max_sequence_length,), dtype="int32")

    token_emb = keras.layers.Embedding(
        input_dim=options.vocab_sz, output_dim=options.intermediate_dim
    )
    pos_emb = keras.layers.Embedding(
        input_dim=maxlen, output_dim=options.intermediate_dim
    )
    decoders = [
        keras_hub.layers.TransformerDecoder(
            name=f"decoder_{d_id}",
            intermediate_dim=options.hidden_dim,
            num_heads=options.num_heads,
            dropout=options.dropout,  # type: ignore
        )
        for d_id in range(options.num_layers)
    ]

    # Create a simple model containing the decoder.

    x = token_emb(mod_input)
    position_ids = keras.ops.arange(start=0, stop=maxlen, step=1)
    x = x + pos_emb(position_ids)
    for decoder in decoders:
        x = decoder(x)
    x = x[:, -1, :]
    x = keras.layers.Dense(options.vocab_sz, name="token_logits")(x)
    x = keras.layers.Softmax()(x)

    output = x
    model = keras.Model(
        inputs=mod_input,
        outputs=output,
    )
    model.summary()
    return model


def nll(p: npt.ArrayLike, c: npt.ArrayLike) -> npt.NDArray[np.floating]:
    p_arr = np.asarray(p)
    c_arr = np.asarray(c, dtype=np.intp)
    return -np.log(p_arr[np.arange(p_arr.shape[0]), c_arr])


def train_model(
    model: keras.Model,
    data_src: pathlib.Path,
    log_dir: pathlib.Path,
    options: TransformerOptions,
    val_data_src: pathlib.Path | None = None,
):
    window_sz = options.max_sequence_length
    stride = max(1, int(options.stride))

    def _window_count(seq_len: int) -> int:
        usable = int(seq_len) - int(window_sz)
        if usable <= 0:
            return 0
        return ((usable - 1) // stride) + 1

    def _count_windows(src: pathlib.Path) -> int:
        total = 0
        for sequence in load_data(src):
            total += _window_count(int(len(sequence)))
        return int(total)

    def _gen_windows(src: pathlib.Path) -> typing.Iterable[tuple[TrainSequence, int]]:
        for sequence in load_data(src):
            data = np.array(sequence, dtype="int32")
            for i in range(0, len(sequence) - window_sz, stride):
                yield (
                    data[i : i + window_sz],
                    int(data[i + window_sz]),
                )

    if val_data_src is None:
        total_windows = _count_windows(data_src)
        if total_windows < 2:
            raise ValueError(
                "Not enough token windows for anomaly model training "
                f"(total_windows={total_windows}, max_sequence_length={window_sz}, stride={stride})"
            )

        train_count = max(1, int(round(total_windows * 0.8)))
        train_count = min(train_count, total_windows - 1)
        val_count = total_windows - train_count

        def gen_windows(split: str) -> typing.Iterable[tuple[TrainSequence, int]]:
            idx = 0
            for item in _gen_windows(data_src):
                is_train = idx < train_count
                if (split == "train" and is_train) or (split == "val" and not is_train):
                    yield item
                idx += 1

        train_ds = tf.data.Dataset.from_generator(
            lambda: gen_windows("train"),
            output_signature=(
                tf.TensorSpec((window_sz,), dtype="int32"),
                tf.TensorSpec((), dtype="int32"),
            ),
        )
        val_ds = tf.data.Dataset.from_generator(
            lambda: gen_windows("val"),
            output_signature=(
                tf.TensorSpec((window_sz,), dtype="int32"),
                tf.TensorSpec((), dtype="int32"),
            ),
        )
    else:
        train_count = _count_windows(data_src)
        val_count = _count_windows(val_data_src)
        if train_count < 1:
            raise ValueError(
                "Not enough token windows for anomaly model training "
                f"(train_windows={train_count}, max_sequence_length={window_sz}, stride={stride})"
            )
        if val_count < 1:
            raise ValueError(
                "Not enough token windows for anomaly model validation "
                f"(val_windows={val_count}, max_sequence_length={window_sz}, stride={stride})"
            )

        train_ds = tf.data.Dataset.from_generator(
            lambda: _gen_windows(data_src),
            output_signature=(
                tf.TensorSpec((window_sz,), dtype="int32"),
                tf.TensorSpec((), dtype="int32"),
            ),
        )
        val_ds = tf.data.Dataset.from_generator(
            lambda: _gen_windows(val_data_src),
            output_signature=(
                tf.TensorSpec((window_sz,), dtype="int32"),
                tf.TensorSpec((), dtype="int32"),
            ),
        )

    batch_size = 16
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        start_from_epoch=1,
        restore_best_weights=True,
    )
    tensorboard_log_dir = log_dir
    tensorboard_log_dir.mkdir(parents=True, exist_ok=True)
    tensorboard = keras.callbacks.TensorBoard(
        log_dir=str(tensorboard_log_dir),
        histogram_freq=0,
        write_graph=False,
        update_freq="epoch",
        profile_batch=0,
    )

    train_ds = (
        train_ds.shuffle(min(8192, train_count), reshuffle_each_iteration=True)
        .batch(batch_size)
        .repeat()
    )
    val_ds = val_ds.batch(batch_size).repeat()

    model.fit(
        train_ds,
        validation_data=val_ds,
        steps_per_epoch=max(1, int(np.ceil(train_count / batch_size))),
        validation_steps=max(1, int(np.ceil(val_count / batch_size))),
        epochs=50,
        verbose=0,  # type: ignore
        callbacks=[early_stopping, tensorboard],
    )


def smooth(data: npt.NDArray[np.float32], window: int = 5) -> npt.NDArray[np.float32]:
    arr = np.asarray(data, dtype=np.float32)
    window = min(window, arr.shape[0])
    if window <= 1:
        return arr.copy()

    left = window // 2
    right = window - 1 - left
    padded = np.pad(arr, (left, right), mode="edge")

    csum = np.empty(padded.shape[0] + 1, dtype=np.float32)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])

    return (csum[window:] - csum[:-window]) / np.float32(window)


def load_data(
    src: pathlib.Path, dtype: npt.DTypeLike = "int32"
) -> typing.Iterable[TrainSequence]:
    if not os.path.isdir(src):
        paths = [src]
    else:
        paths = [src / p for p in os.listdir(src)]
    for p in paths:
        d = _load_one(p, dtype)
        if d is not None:
            yield d


def _load_one(p: pathlib.Path, dtype: npt.DTypeLike = "int32"):
    if p.is_file() and p.suffix in {".np", ".npy"}:
        return np.load(p)
    if p.is_file() and p.suffix == ".csv":
        return np.loadtxt(p, dtype=dtype)
    return None


def eval_one(
    prompt: TrainSequence, expected_token: TrainSequence, model: keras.Model
) -> npt.NDArray[np.float32]:
    probs = model(prompt, training=False)
    probs = np.asarray(probs)
    predicted = np.argmax(probs, axis=-1)

    res = nll(probs, expected_token)
    # res = np.ones_like(expected_token, dtype="float32")
    res[predicted == expected_token] = 0.0

    return res


def eval(
    data_src: pathlib.Path,
    experiment_options: ExperimentOptions,
    model: keras.Model,
    batch_sz: int = 256,
) -> EvalSequence:
    options: TransformerOptions = experiment_options.transformer_options
    sequence = _load_one(data_src)
    assert sequence is not None
    data = np.array(sequence, dtype="int32")
    seq_len = int(data.shape[0])
    context_len = int(options.max_sequence_length)
    prefix_len = min(context_len, seq_len)
    if seq_len <= context_len:
        return np.zeros((seq_len,), dtype="float32")

    prefix = [0.0] * prefix_len
    batch = np.zeros((batch_sz, options.max_sequence_length), dtype="int32")
    exp = np.zeros((batch_sz,), dtype="int32")

    last_start = len(sequence) - options.max_sequence_length
    res = []
    for i_start in tqdm.trange(0, last_start, batch_sz):
        i_end = min(i_start + batch_sz, last_start)
        curr_sz = i_end - i_start

        for j, i in enumerate(range(i_start, i_end)):
            batch[j, :] = data[i : i + options.max_sequence_length]
            exp[j] = data[i + options.max_sequence_length]
        e = eval_one(prompt=batch[:curr_sz], expected_token=exp[:curr_sz], model=model)
        res.extend(e[:curr_sz])
    return np.array(prefix + res, dtype="float32")


def run_anomaly_analysis(
    data_src: pathlib.Path,
    eval_data_src: pathlib.Path,
    eval_dst: pathlib.Path,
    wpath: pathlib.Path,
    experiment_options: ExperimentOptions,
    retrain_models: bool = True,
    reassess: bool = False,
    val_data_src: pathlib.Path | None = None,
):
    options: TransformerOptions = experiment_options.transformer_options
    model = build_model(options)
    if wpath.exists() and wpath.is_file():
        model.load_weights(str(wpath))
        if retrain_models:
            print(
                "[phase] anomaly weights found, but retrain requested " f"path={wpath}"
            )
        else:
            print(f"[phase] reusing anomaly weights path={wpath}")
        should_train = retrain_models
    else:
        print(f"[phase] anomaly weights missing, training model path={wpath}")
        should_train = True

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        jit_compile=False,  # type: ignore
    )
    log_dir = experiment_options.custom_state / "transformer_train_log"
    if should_train:
        train_model(
            model,
            data_src,
            log_dir,
            options,
            val_data_src=val_data_src,
        )
        os.makedirs(wpath.parent, exist_ok=True)
        model.save_weights(str(wpath))

    # Skip re-evaluation if already done and not forcing reassess.
    # Weights are always ensured above so that train_eval.csv can be computed.
    if eval_dst.exists() and not reassess:
        return

    os.makedirs(eval_dst.parent, exist_ok=True)

    eval_res = eval(eval_data_src, experiment_options, model, batch_sz=1024)
    if eval_dst.suffix == ".csv":
        np.savetxt(eval_dst, eval_res, delimiter=",")
    else:
        np.save(eval_dst, eval_res)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a transformer model and run a sample prediction."
    )
    # base_dir = pathlib.Path("vqvae") / "ucr_17"
    parser.add_argument(
        "--dataset-dir",
        type=pathlib.Path,
        default=pathlib.Path("vqvae") / "ucr_17",
        help="Path to the training data directory.",
    )

    return parser.parse_args()


# if __name__ == "__main__":
#     args = parse_args()
#     base_dir: pathlib.Path = args.dataset_dir
#     run_testcase(
#         base_dir / "train_tokens.csv",
#         base_dir / "transformer_options.json",
#         base_dir / "all_tokens.csv",
#         base_dir / "eval.csv",
#     )
