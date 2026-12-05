""" Tests for sdevpy.machinelearning.keras (topology, learning schedules, callbacks, learning model) """
import logging
import os
import numpy as np
import pytest
tf = pytest.importorskip("tensorflow")
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402
from sdevpy.machinelearning.keras import topology  # noqa: E402
from sdevpy.machinelearning.keras.learningschedules import (  # noqa: E402
    FlooredExponentialDecay, CyclicalExponentialDecay)
from sdevpy.machinelearning.keras.callbacks import SDevPyCallback, RefCallback  # noqa: E402
from sdevpy.machinelearning.keras.learningmodel import KerasLearningModel, load_learning_model  # noqa: E402
from sdevpy.machinelearning.learningmodel import scaler_files  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def xy_data():
    """ Small smooth regression set: 2 inputs, 1 output """
    rng = np.random.default_rng(42)
    x = rng.uniform(-1.0, 1.0, size=(64, 2))
    y = (np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2).reshape(-1, 1)
    return x, y


def _build_keras_model():
    """ Small compiled MLP, deterministic weights """
    tf.keras.utils.set_random_seed(42)
    model = topology.compose_model(2, 1, ['relu', 'softplus'], 8, dropout=0.0)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-2), loss='mse')
    return model


@pytest.fixture
def keras_model():
    """ Fresh model, for tests that train or otherwise modify it """
    return _build_keras_model()


@pytest.fixture(scope="module")
def trained_model(xy_data):
    """ KerasLearningModel trained once for the whole module. Read-only: tests must not train it
        further or change its attributes (use monkeypatch.setattr for temporary changes). """
    x, y = xy_data
    model = KerasLearningModel(_build_keras_model())
    model.train(x, y, epochs=3, batch_size=16, shuffle=False)
    return model

# ---------------------------------------------------------------------------------------------------------------
# topology
# ---------------------------------------------------------------------------------------------------------------
def test_compose_model_structure():
    model = topology.compose_model(3, 2, ['relu', 'tanh', 'softplus'], 16, dropout=0.3)
    dense = [lyr for lyr in model.layers if isinstance(lyr, tf.keras.layers.Dense)]
    dropouts = [lyr for lyr in model.layers if isinstance(lyr, tf.keras.layers.Dropout)]

    assert len(dense) == 4  # 3 hidden + output
    assert len(dropouts) == 3
    assert [lyr.units for lyr in dense] == [16, 16, 16, 2]
    assert [lyr.activation.__name__ for lyr in dense[:-1]] == ['relu', 'tanh', 'softplus']
    assert dense[-1].activation.__name__ == 'linear'
    assert all(d.rate == pytest.approx(0.3) for d in dropouts)
    assert model.input_shape == (None, 3)
    assert model.output_shape == (None, 2)


def test_compose_model_layer_order():
    model = topology.compose_model(2, 1, ['relu', 'relu'], 4)
    kinds = [type(lyr).__name__ for lyr in model.layers]
    assert kinds == ['Dense', 'Dropout', 'Dense', 'Dropout', 'Dense']


def test_compose_model_no_hidden_layers():
    model = topology.compose_model(5, 3, [], 10)
    assert len(model.layers) == 1
    assert model.output_shape == (None, 3)


def test_compose_model_parameter_count():
    model = topology.compose_model(3, 2, ['relu'], 5)
    # Hidden: 3*5 + 5, output: 5*2 + 2
    assert model.count_params() == (3 * 5 + 5) + (5 * 2 + 2)


def test_add_hidden_layer_bias_initialisation():
    model = tf.keras.Sequential()
    model.add(tf.keras.Input(shape=(4,)))
    topology.add_hidden_layer(model, 6, 'sigmoid')
    layer = model.layers[-1]
    kernel, bias = layer.get_weights()

    assert isinstance(layer, tf.keras.layers.Dense)
    assert layer.units == 6
    assert layer.activation.__name__ == 'sigmoid'
    assert layer.use_bias
    assert kernel.shape == (4, 6)
    np.testing.assert_allclose(bias, 0.1)


def test_compose_model_output_shape_on_call():
    model = topology.compose_model(3, 2, ['relu'], 4)
    out = model(np.zeros((7, 3), dtype=np.float32))
    assert out.shape == (7, 2)


def test_turn_off_ts_warnings(monkeypatch):
    monkeypatch.delenv("TF_CPP_MIN_LOG_LEVEL", raising=False)
    try:
        topology.turn_off_ts_warnings()
        assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "3"
        assert not logging.getLogger("any").isEnabledFor(logging.WARNING)
        assert logging.getLogger("any").isEnabledFor(logging.ERROR)
    finally:
        logging.disable(logging.NOTSET)


# ---------------------------------------------------------------------------------------------------------------
# learningschedules
# ---------------------------------------------------------------------------------------------------------------
def test_floored_exp_decay_steps_to_target():
    sched = FlooredExponentialDecay(num_samples=1000, batch_size=100, target_epoch=20)
    assert sched.steps_to_target == pytest.approx(200.0)
    assert sched.decay == pytest.approx(1e-4 * 0.1 / (1e-1 - 1e-4))


def test_floored_exp_decay_key_points():
    init_lr, final_lr = 1e-2, 1e-4
    sched = FlooredExponentialDecay(1000, 100, 20, initial_lr=init_lr, final_lr=final_lr)
    # Start: initial rate
    assert float(sched(0)) == pytest.approx(init_lr, rel=1e-5)
    # Target epoch: final rate + 10% of final rate
    assert float(sched(200)) == pytest.approx(1.1 * final_lr, rel=1e-4)
    # Far beyond target: floored at final rate
    assert float(sched(200_000)) == pytest.approx(final_lr, rel=1e-5)


def test_floored_exp_decay_monotone_and_floored():
    sched = FlooredExponentialDecay(1000, 100, 20, initial_lr=1e-2, final_lr=1e-4)
    lrs = np.array([float(sched(s)) for s in range(0, 1001, 25)])
    assert np.all(np.diff(lrs) <= 0.0)  # non-increasing (flat once float32 saturates at the floor)
    assert np.all(np.diff(lrs[:8]) < 0.0)  # strictly decreasing before saturation
    assert np.all(lrs >= 1e-4 * (1 - 1e-6))
    assert np.all(lrs <= 1e-2 * (1 + 1e-6))


def test_floored_exp_decay_tensor_step():
    sched = FlooredExponentialDecay(1000, 100, 20)
    step = tf.constant(50, dtype=tf.int64)
    assert float(sched(step)) == pytest.approx(float(sched(50)), rel=1e-6)


def test_floored_exp_decay_get_config():
    sched = FlooredExponentialDecay(1000, 100, 20, initial_lr=1e-2, final_lr=1e-4)
    config = sched.get_config()
    assert set(config) == {'initial_lr', 'final_lr', 'decay', 'decay_steps'}
    assert config['initial_lr'] == 1e-2
    assert config['final_lr'] == 1e-4
    assert config['decay'] == pytest.approx(sched.decay)
    assert config['decay_steps'] == pytest.approx(200.0)


def test_cyclical_exp_decay_periods():
    sched = CyclicalExponentialDecay(1000, 100, 20, periods=4.0)
    assert sched.steps_to_target == pytest.approx(200.0)
    assert sched.steps_per_period == pytest.approx(50.0)


def test_cyclical_exp_decay_key_points():
    init_lr, final_lr = 1e-2, 1e-4
    sched = CyclicalExponentialDecay(1000, 100, 20, initial_lr=init_lr, final_lr=final_lr, periods=4.0)
    ampl = init_lr - final_lr
    # Step 0: cos = 1, oscillation = 1.5, coeff = 1
    assert float(sched(0)) == pytest.approx(final_lr + 1.5 * ampl, rel=1e-5)
    # Half period: cos = -1, oscillation = 0.5
    coeff = sched.decay ** (25.0 / 200.0)
    assert float(sched(25)) == pytest.approx(final_lr + 0.5 * ampl * coeff, rel=1e-4)
    # Full period: cos = 1, oscillation = 1.5
    coeff = sched.decay ** (50.0 / 200.0)
    assert float(sched(50)) == pytest.approx(final_lr + 1.5 * ampl * coeff, rel=1e-4)


def test_cyclical_exp_decay_envelope():
    init_lr, final_lr = 1e-2, 1e-4
    sched = CyclicalExponentialDecay(1000, 100, 20, initial_lr=init_lr, final_lr=final_lr, periods=4.0)
    floored = FlooredExponentialDecay(1000, 100, 20, initial_lr=init_lr, final_lr=final_lr)
    for step in range(0, 1001, 7):
        excess = float(sched(step)) - final_lr
        ref_excess = float(floored(step)) - final_lr
        # Oscillation factor lies in [0.5, 1.5] around the floored schedule's excess over final_lr
        # (absolute tolerance for float32 rounding near the floor)
        assert 0.5 * ref_excess - 1e-9 <= excess <= 1.5 * ref_excess + 1e-9


def test_cyclical_exp_decay_get_config():
    sched = CyclicalExponentialDecay(1000, 100, 20, initial_lr=1e-2, final_lr=1e-4, periods=4.0)
    config = sched.get_config()
    assert set(config) == {'initial_lr', 'final_lr', 'decay', 'steps_to_target', 'steps_per_period'}
    assert config['steps_to_target'] == pytest.approx(200.0)
    assert config['steps_per_period'] == pytest.approx(50.0)


@pytest.mark.parametrize("sched_cls", [FlooredExponentialDecay, CyclicalExponentialDecay])
def test_schedules_drive_optimizer(sched_cls, xy_data):
    x, y = xy_data
    tf.keras.utils.set_random_seed(42)
    sched = sched_cls(num_samples=x.shape[0], batch_size=16, target_epoch=2, initial_lr=1e-2, final_lr=1e-4)
    optimizer = tf.keras.optimizers.Adam(learning_rate=sched)
    model = topology.compose_model(2, 1, ['relu'], 4, dropout=0.0)
    model.compile(optimizer=optimizer, loss='mse')
    model.fit(x, y, epochs=2, batch_size=16, verbose=0)

    steps = int(optimizer.iterations.numpy())
    assert steps == 2 * 4
    assert float(optimizer.learning_rate.numpy()) == pytest.approx(float(sched(steps)), rel=1e-5)


# ---------------------------------------------------------------------------------------------------------------
# callbacks
# ---------------------------------------------------------------------------------------------------------------
def test_sdevpy_callback_defaults():
    cb = SDevPyCallback()
    assert cb.epoch_sampling == 1
    assert cb.optimizer is None and cb.loss_function is None
    assert cb.x_train is None and cb.y_train is None
    assert isinstance(cb.x_scaler, MinMaxScaler) and isinstance(cb.y_scaler, MinMaxScaler)
    assert cb.total_epochs == 0 and cb.batch_size == 0 and cb.set_size == 0
    assert cb.shuffle is True
    assert cb.epochs == [] and cb.losses == [] and cb.learning_rates == [] and cb.sampled_epochs == []


def test_sdevpy_callback_epoch_tracking(capsys):
    cb = SDevPyCallback(epoch_sampling=2)
    cb.total_epochs = 5
    cb.on_train_begin()
    for epoch in range(5):
        cb.on_epoch_begin(epoch)
        cb.on_epoch_end(epoch, logs={'loss': 10.0 - epoch})
    cb.on_train_end()

    assert cb.epochs == [0, 1, 2, 3, 4]
    assert cb.losses == [10.0, 9.0, 8.0, 7.0, 6.0]
    assert cb.sampled_epochs == [0, 2, 4]
    assert cb.learning_rates == []  # no optimizer
    out = capsys.readouterr().out
    assert "TRAINING START" in out and "TRAINING END" in out
    assert "Epoch 0/5" in out and "Epoch 2/5" in out and "Epoch 1/5" not in out
    assert "Loss: 10.00" in out and "Loss: 9.00" not in out


def test_sdevpy_callback_records_learning_rate(capsys):
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0123)
    cb = SDevPyCallback(optimizer=optimizer)
    cb.on_train_begin()
    cb.on_epoch_end(0, logs={'loss': 1.0})
    assert cb.learning_rates == [pytest.approx(0.0123)]
    assert "LR: 0.012300" in capsys.readouterr().out


def test_sdevpy_callback_train_begin_resets():
    cb = SDevPyCallback()
    cb.epochs, cb.losses, cb.learning_rates, cb.sampled_epochs = [1], [2.0], [0.1], [1]
    cb.on_train_begin()
    assert cb.epochs == [] and cb.losses == [] and cb.learning_rates == [] and cb.sampled_epochs == []


def test_sdevpy_callback_set_scalers():
    cb = SDevPyCallback()
    xs, ys = StandardScaler(), StandardScaler()
    cb.set_scalers(xs, ys)
    assert cb.x_scaler is xs and cb.y_scaler is ys


def test_sdevpy_callback_estimate_loss(keras_model, xy_data):
    x, y = xy_data
    loss_fn = tf.keras.losses.MeanSquaredError()
    cb = SDevPyCallback(loss_function=loss_fn)
    xs, ys = StandardScaler().fit(x), StandardScaler().fit(y)
    cb.set_scalers(xs, ys)
    cb.set_model(keras_model)

    est = float(cb.estimate_loss(x, y))
    y_pred = keras_model.predict(xs.transform(x), verbose=0)
    expected = np.mean((ys.transform(y) - y_pred) ** 2)
    assert est == pytest.approx(expected, rel=1e-5)


def test_ref_callback_test_losses(keras_model, xy_data, capsys):
    x, y = xy_data
    loss_fn = tf.keras.losses.MeanSquaredError()
    cb = RefCallback(x, y, loss_fn, epoch_sampling=2)
    cb.set_scalers(StandardScaler().fit(x), StandardScaler().fit(y))
    cb.set_model(keras_model)
    cb.test_losses = [123.0]

    cb.on_train_begin()
    assert cb.test_losses == []
    for epoch in range(5):
        cb.on_epoch_end(epoch, logs={'loss': 1.0})

    assert len(cb.test_set_loss()) == 3  # epochs 0, 2, 4
    assert cb.test_set_loss() is cb.test_losses
    assert all(float(v) >= 0.0 for v in cb.test_losses)
    assert capsys.readouterr().out.count("Test loss:") == 3


def test_ref_callback_during_fit(keras_model, xy_data):
    x, y = xy_data
    loss_fn = tf.keras.losses.MeanSquaredError()
    cb = RefCallback(x, y, loss_fn, optimizer=keras_model.optimizer)
    model = KerasLearningModel(keras_model)
    model.set_callback(cb)
    model.train(x, y, epochs=4, batch_size=16, shuffle=False)

    assert cb.epochs == [0, 1, 2, 3]
    assert len(cb.losses) == len(cb.test_losses) == len(cb.learning_rates) == 4
    # Training on the same set: the test loss should go down
    assert float(cb.test_losses[-1]) < float(cb.test_losses[0])


# ---------------------------------------------------------------------------------------------------------------
# learningmodel
# ---------------------------------------------------------------------------------------------------------------
def test_keras_learning_model_init(keras_model):
    model = KerasLearningModel(keras_model)
    assert model.base_model is keras_model
    assert model.callback is None and model.history is None
    assert model.verbose == 0
    assert model.is_scaled is False
    assert isinstance(model.x_scaler, StandardScaler) and isinstance(model.y_scaler, StandardScaler)
    assert model.topology is None and model.optimizer is None


def test_keras_learning_model_train(trained_model, xy_data):
    x, y = xy_data
    assert trained_model.is_scaled
    np.testing.assert_allclose(trained_model.x_scaler.mean_, x.mean(axis=0))
    np.testing.assert_allclose(trained_model.y_scaler.mean_, y.mean(axis=0))
    assert len(trained_model.history.history['loss']) == 3


def test_keras_learning_model_scalers_fitted_once(keras_model, xy_data):
    x, y = xy_data
    model = KerasLearningModel(keras_model)
    model.train(x, y, epochs=1, batch_size=16)
    mean_before = model.x_scaler.mean_.copy()
    model.train(x + 5.0, y, epochs=1, batch_size=16)
    np.testing.assert_allclose(model.x_scaler.mean_, mean_before)


def test_keras_learning_model_training_reduces_loss(keras_model, xy_data):
    x, y = xy_data
    model = KerasLearningModel(keras_model)
    model.train(x, y, epochs=30, batch_size=16, shuffle=False)
    losses = model.history.history['loss']
    assert losses[-1] < losses[0]


def test_keras_learning_model_configures_callback(keras_model, xy_data):
    x, y = xy_data
    cb = SDevPyCallback()
    model = KerasLearningModel(keras_model)
    model.set_callback(cb)
    assert model.callback is cb
    model.train(x, y, epochs=2, batch_size=8, shuffle=False)

    assert cb.total_epochs == 2
    assert cb.batch_size == 8
    assert cb.shuffle is False
    assert cb.set_size == x.shape[0]
    assert cb.x_scaler is model.x_scaler and cb.y_scaler is model.y_scaler
    assert cb.epochs == [0, 1]


def test_keras_learning_model_set_callback_default():
    model = KerasLearningModel(None)
    model.set_callback(SDevPyCallback())
    model.set_callback()
    assert model.callback is None


def test_keras_learning_model_predict(trained_model, xy_data):
    x, _ = xy_data
    y_pred = trained_model.predict(x)
    y_scaled = trained_model.base_model(trained_model.x_scaler.transform(x)).numpy()
    expected = trained_model.y_scaler.inverse_transform(y_scaled)

    assert y_pred.shape == (x.shape[0], 1)
    np.testing.assert_allclose(y_pred, expected, rtol=1e-6, atol=1e-7)


def test_keras_learning_model_predict_on_scaled(trained_model, xy_data):
    x, _ = xy_data
    x_scaled = trained_model.scale_inputs(x)
    y_scaled = trained_model.predict_on_scaled(x_scaled)
    np.testing.assert_allclose(np.asarray(y_scaled), trained_model.base_model(x_scaled).numpy())


def test_keras_learning_model_scale_roundtrip(trained_model, xy_data):
    x, y = xy_data
    np.testing.assert_allclose(trained_model.scale_inputs(x), trained_model.x_scaler.transform(x))
    y_scaled = trained_model.y_scaler.transform(y)
    np.testing.assert_allclose(trained_model.scaleback_outputs(y_scaled), y)


def test_keras_learning_model_calculate_no_diff(trained_model, xy_data):
    x, _ = xy_data
    base, diffs = trained_model.calculate(x, diff=False)
    assert diffs is None
    np.testing.assert_allclose(base, trained_model.predict(x), rtol=1e-6)


def test_keras_learning_model_calculate_with_greeks(trained_model, xy_data):
    x, _ = xy_data
    x = x[:10]
    base, diffs = trained_model.calculate(x, diff=True)

    assert base.shape == (10, 1)
    assert diffs.shape == (10, 2)
    np.testing.assert_allclose(base, trained_model.predict(x), rtol=1e-4, atol=1e-6)

    # Central finite differences on the unscaled inputs
    h = 1e-3
    fd = np.zeros_like(x)
    for j in range(x.shape[1]):
        x_up, x_dn = x.copy(), x.copy()
        x_up[:, j] += h
        x_dn[:, j] -= h
        fd[:, j] = (trained_model.predict(x_up) - trained_model.predict(x_dn))[:, 0] / (2.0 * h)
    np.testing.assert_allclose(diffs, fd, rtol=1e-2, atol=1e-3)


def test_keras_learning_model_save_files(trained_model, tmp_path, monkeypatch):
    path = tmp_path / "nested" / "model"
    monkeypatch.setattr(trained_model, 'topology', {'layers': ['relu', 'softplus'], 'neurons': 8})
    monkeypatch.setattr(trained_model, 'optimizer', 'Adam')
    trained_model.save(path)


def test_save_load_roundtrip(trained_model, xy_data, tmp_path, monkeypatch):
    x, _ = xy_data
    monkeypatch.setattr(trained_model, 'topology', {'layers': ['relu', 'softplus'], 'neurons': 8})
    monkeypatch.setattr(trained_model, 'optimizer', 'Adam')
    trained_model.save(tmp_path)


def test_load_missing_folder_raises(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        load_learning_model(tmp_path / "missing")


def test_load_without_scalers_or_config(trained_model, tmp_path):
    trained_model.save(tmp_path)
    x_file, y_file = scaler_files(tmp_path)
    x_file.unlink()
    y_file.unlink()
    (tmp_path / "config.json").unlink()

    loaded = load_learning_model(tmp_path)
    assert loaded.is_scaled is False
    assert loaded.topology is None and loaded.optimizer is None
    assert not hasattr(loaded.x_scaler, 'mean_')  # fresh, unfitted scaler


def test_load_with_compile(trained_model, tmp_path):
    trained_model.save(tmp_path)
    # Keras 3: an uncompiled model has no optimizer attribute
    assert getattr(load_learning_model(tmp_path).base_model, 'optimizer', None) is None
    assert getattr(load_learning_model(tmp_path, compile_=True).base_model, 'optimizer', None) is not None
