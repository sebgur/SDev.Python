""" Tests for sdevpy.machinelearning.pytorch (losses, topology, learning schedules, learning model) """
import math
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.optim.lr_scheduler import (MultiStepLR, ExponentialLR, CosineAnnealingLR,  # noqa: E402
                                      OneCycleLR, LambdaLR)
from sdevpy.machinelearning.learningmodel import MlpTopology, scaler_files  # noqa: E402
from sdevpy.machinelearning.pytorch.losses import bps_rmse_loss  # noqa: E402
from sdevpy.machinelearning.pytorch.topology import compose_mlp, _get_activation  # noqa: E402
from sdevpy.machinelearning.pytorch import learningschedules as lrmod  # noqa: E402
from sdevpy.machinelearning.pytorch.learningmodel import (TorchMultiLayerPerceptron,  # noqa: E402
                                                          load_model, set_seed)

CPU = torch.device('cpu')
ACTIVATIONS = ['relu', 'tanh', 'sigmoid', 'leaky_relu', 'relu6', 'elu', 'selu', 'prelu', 'gelu', 'silu',
               'mish', 'softplus', 'softsign', 'hardtanh', 'hardsigmoid', 'hardswish', 'logsigmoid',
               'tanhshrink', 'softshrink', 'hardshrink']


# ---------------------------------------------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def xy_data():
    """ Small smooth regression set: 2 inputs, 1 output """
    rng = np.random.default_rng(42)
    x = rng.uniform(-1.0, 1.0, size=(64, 2))
    y = (np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2).reshape(-1, 1)
    return x, y


def _topology(dropout=0.0):
    return MlpTopology(input_dim=2, output_dim=1, layers=['relu', 'softplus'], neurons=8, dropout=dropout)


def _model(dropout=0.0, lr=1e-2):
    """ Fresh model with loss and optimizer set, deterministic weights """
    set_seed(42)
    model = TorchMultiLayerPerceptron(_topology(dropout), device=CPU)
    model.set_loss(nn.MSELoss())
    model.set_optimizer('adam', lr)
    return model


def _optimizer(lr=0.1):
    return torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=lr)


def _lr_path(optimizer, scheduler, n_steps):
    """ LR before any step, then after each of n_steps steps """
    lrs = [scheduler.get_last_lr()[0]]
    for _ in range(n_steps):
        optimizer.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])
    return lrs


@pytest.fixture(scope="module")
def trained_model(xy_data):
    """ Trained once for the whole module. Read-only: tests must not train it further. """
    x, y = xy_data
    model = _model()
    model.train(x, y, epochs=3, batch_size=16, shuffle=False)
    return model


# ---------------------------------------------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------------------------------------------
def test_bps_rmse_loss():
    pred = torch.tensor([0.0100, 0.0200, 0.0300])
    target = torch.tensor([0.0101, 0.0198, 0.0300])
    expected = 10000.0 * math.sqrt((1e-4 ** 2 + 2e-4 ** 2) / 3.0)
    assert bps_rmse_loss(pred, target).item() == pytest.approx(expected, rel=1e-4)
    assert bps_rmse_loss(target, target).item() == 0.0


def test_bps_rmse_loss_is_differentiable():
    pred = torch.tensor([1.0, 2.0], requires_grad=True)
    bps_rmse_loss(pred, torch.tensor([0.0, 0.0])).backward()
    assert pred.grad is not None and torch.all(pred.grad > 0)


# ---------------------------------------------------------------------------------------------------------------
# topology
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ACTIVATIONS)
def test_get_activation(name):
    act = _get_activation(name)
    assert isinstance(act, nn.Module)
    assert act(torch.linspace(-2.0, 2.0, 5)).shape == (5,)


def test_get_activation_returns_fresh_instances():
    assert _get_activation('prelu') is not _get_activation('prelu')  # PReLU is learnable: must not be shared


def test_get_activation_invalid():
    with pytest.raises(ValueError, match="Unsupported activation"):
        _get_activation('swoosh')


def test_compose_mlp_structure():
    topo = MlpTopology(input_dim=3, output_dim=2, layers=['relu', 'tanh', 'softplus'], neurons=16, dropout=0.3)
    model = compose_mlp(topo, bias=0.2)
    assert isinstance(model, nn.Sequential)
    assert len(model) == 3 * 3 + 1  # (linear, activation, dropout) per hidden layer + output

    linears = [m for m in model if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(3, 16), (16, 16), (16, 16), (16, 2)]
    assert [type(model[i]) for i in (1, 4, 7)] == [nn.ReLU, nn.Tanh, nn.Softplus]
    assert all(isinstance(model[i], nn.Dropout) and model[i].p == 0.3 for i in (2, 5, 8))

    for lin in linears[:-1]:  # Hidden biases set to constant
        assert torch.all(lin.bias == 0.2)
    assert not torch.all(linears[-1].bias == 0.2)  # Output layer keeps default init

    out = model(torch.zeros(5, 3))
    assert out.shape == (5, 2)


def test_compose_mlp_no_hidden_layer():
    model = compose_mlp(MlpTopology(input_dim=4, output_dim=1, layers=[], neurons=8, dropout=0.0))
    assert len(model) == 1 and (model[0].in_features, model[0].out_features) == (4, 1)


def test_compose_mlp_xavier_init():
    set_seed(0)
    model = compose_mlp(MlpTopology(input_dim=200, output_dim=1, layers=['relu'], neurons=300, dropout=0.0))
    std = model[0].weight.std().item()
    assert std == pytest.approx(math.sqrt(2.0 / (200 + 300)), rel=0.05)


# ---------------------------------------------------------------------------------------------------------------
# learningschedules
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, cls", [
    ("multistep", MultiStepLR), ("exponential", ExponentialLR), ("cosine", CosineAnnealingLR),
    ("onecycle", OneCycleLR), ("lambda", LambdaLR), ("constant", lrmod.ConstantLR),
    ("step", lrmod.StepDecay), ("linear", lrmod.LinearLR),
    ("floored_exponentialdecay", lrmod.FlooredExponentialDecay),
    ("cyclical_exponentialdecay", lrmod.CyclicalExponentialDecay),
])
def test_registry(name, cls):
    assert lrmod._SCHEDULER_REGISTRY[name] is cls


def test_create_builtin_scheduler():
    opt = _optimizer(0.1)
    sched = lrmod.create_scheduler("exponential", opt, gamma=0.5)
    assert isinstance(sched, ExponentialLR)
    assert _lr_path(opt, sched, 2) == pytest.approx([0.1, 0.05, 0.025])


def test_create_unknown_scheduler():
    with pytest.raises(ValueError, match="Unknown scheduler 'nope'.*constant"):
        lrmod.create_scheduler("nope", _optimizer())


def test_register_scheduler(monkeypatch):
    monkeypatch.setattr(lrmod, "_SCHEDULER_REGISTRY", dict(lrmod._SCHEDULER_REGISTRY))

    @lrmod.register_scheduler("my_constant")
    class MyConstant(lrmod.ConstantLR):
        pass

    assert isinstance(lrmod.create_scheduler("my_constant", _optimizer()), MyConstant)


def test_constant_lr():
    opt = _optimizer(0.1)
    sched = lrmod.create_scheduler("constant", opt)
    assert _lr_path(opt, sched, 5) == pytest.approx([0.1] * 6)


def test_step_decay_integer_steps_per_epoch():
    opt = _optimizer(0.1)
    # 4 steps per epoch, drop every 2 epochs -> every 8 steps
    sched = lrmod.create_scheduler("step", opt, n_samples=64, batch_size=16, n_epochs_between_drops=2, gamma=0.5)
    lrs = _lr_path(opt, sched, 17)
    assert lrs[:8] == pytest.approx([0.1] * 8)
    assert lrs[8:16] == pytest.approx([0.05] * 8)
    assert lrs[16] == pytest.approx(0.025)


@pytest.mark.xfail(strict=True, reason="steps_per_epoch = n_samples / batch_size is fractional (3.125 instead of "
                   "the 4 batches DataLoader produces), so StepLR's last_epoch % step_size only hits 0 at step 25")
def test_step_decay_fractional_steps_per_epoch():
    opt = _optimizer(0.1)
    # 100 samples, batch 32 -> DataLoader gives 4 batches per epoch, so the drop should be after step 4
    sched = lrmod.create_scheduler("step", opt, n_samples=100, batch_size=32, n_epochs_between_drops=1, gamma=0.5)
    lrs = _lr_path(opt, sched, 8)
    assert lrs[4] == pytest.approx(0.05)


def test_linear_lr():
    opt = _optimizer(0.1)
    # 2 steps per epoch, 2 epochs -> reaches final_lr after 4 steps, then floored
    sched = lrmod.create_scheduler("linear", opt, n_samples=10, batch_size=5, n_epochs=2, final_lr=0.02)
    assert _lr_path(opt, sched, 6) == pytest.approx([0.1, 0.08, 0.06, 0.04, 0.02, 0.02, 0.02])


def test_floored_exponential_decay():
    init, final = 0.1, 0.01
    opt = _optimizer(init)
    sched = lrmod.create_scheduler("floored_exponentialdecay", opt, n_samples=10, batch_size=5, target_epoch=2,
                                   final_lr=final)
    lrs = _lr_path(opt, sched, 12)
    decay = final * 0.1 / (init - final)
    expected = [final + (init - final) * decay ** (s / 4.0) for s in range(13)]
    assert lrs == pytest.approx(expected)
    assert lrs[0] == pytest.approx(init)
    assert lrs[4] == pytest.approx(1.1 * final)  # 10% of final_lr left at target epoch
    assert all(b < a for a, b in zip(lrs[:-1], lrs[1:], strict=True))
    assert lrs[-1] > final


def test_cyclical_exponential_decay():
    init, final, periods = 0.1, 0.01, 2.0
    opt = _optimizer(init)
    # 2 steps per epoch, target epoch 4 -> 8 steps to target, 4 steps per period
    sched = lrmod.create_scheduler("cyclical_exponentialdecay", opt, n_samples=10, batch_size=5, target_epoch=4,
                                   final_lr=final, periods=periods)
    lrs = _lr_path(opt, sched, 16)
    decay = final * 0.1 / (init - final)
    expected = [final + (init - final) * (2.0 + math.cos(math.tau * s / 4.0)) / 2.0 * decay ** (s / 8.0)
                for s in range(17)]
    assert lrs == pytest.approx(expected)
    assert lrs[0] == pytest.approx(final + 1.5 * (init - final))
    assert all(lr > final for lr in lrs)


def test_custom_schedulers_apply_to_all_param_groups():
    opt = torch.optim.SGD([{'params': [nn.Parameter(torch.zeros(1))]},
                           {'params': [nn.Parameter(torch.zeros(1))]}], lr=0.1)
    sched = lrmod.create_scheduler("floored_exponentialdecay", opt, n_samples=10, batch_size=5, target_epoch=2,
                                   final_lr=0.01)
    opt.step()
    sched.step()
    lrs = [g['lr'] for g in opt.param_groups]
    assert len(lrs) == 2 and lrs[0] == lrs[1] < 0.1


# ---------------------------------------------------------------------------------------------------------------
# learningmodel
# ---------------------------------------------------------------------------------------------------------------
def test_model_init():
    model = TorchMultiLayerPerceptron(_topology())
    expected = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert model.device.type == expected
    assert model.topology == _topology()
    assert isinstance(model.base_model, nn.Sequential)
    assert model.loss is None and model.optimizer is None and model.scheduler is None
    assert model.epoch_sampling is None and not model.is_scaled


def test_set_optimizer():
    model = TorchMultiLayerPerceptron(_topology(), device=CPU)
    model.set_optimizer('Adam', 1e-3)
    assert isinstance(model.optimizer, torch.optim.Adam)
    assert model.optimizer.param_groups[0]['lr'] == 1e-3
    assert isinstance(model.scheduler, lrmod.ConstantLR)  # Default scheduler

    with pytest.raises(ValueError, match="Unknown optimizer"):
        model.set_optimizer('sgd', 1e-3)


def test_set_lr_scheduler():
    model = TorchMultiLayerPerceptron(_topology(), device=CPU)
    with pytest.raises(ValueError, match="Optimizer not set"):
        model.set_lr_scheduler('exponential', gamma=0.9)
    model.set_optimizer('adam', 1e-2)
    model.set_lr_scheduler('exponential', gamma=0.9)
    assert isinstance(model.scheduler, ExponentialLR)
    assert model.scheduler.optimizer is model.optimizer


@pytest.mark.parametrize("missing, match", [("loss", "loss function"), ("optimizer", "optimizer"),
                                            ("scheduler", "scheduler")])
def test_train_requires_setup(xy_data, missing, match):
    x, y = xy_data
    model = _model()
    setattr(model, missing, None)
    with pytest.raises(ValueError, match=match):
        model.train_on_scaled(x, y, epochs=1, batch_size=16, shuffle=False)


def test_train_history(trained_model):
    assert trained_model.is_scaled
    assert trained_model.hist_epochs == [0, 1, 2]
    assert len(trained_model.hist_losses) == 3
    assert trained_model.hist_lr == pytest.approx([1e-2] * 3)
    assert trained_model.test_epochs == [] and trained_model.test_losses == []


def test_train_reduces_loss(xy_data):
    x, y = xy_data
    model = _model()
    model.train(x, y, epochs=30, batch_size=16, shuffle=True)
    assert model.hist_losses[-1] < 0.5 * model.hist_losses[0]


def test_train_steps_scheduler_per_batch(xy_data):
    x, y = xy_data
    model = _model(lr=0.1)
    model.set_lr_scheduler('exponential', gamma=0.5)
    model.train(x, y, epochs=2, batch_size=16, shuffle=False)  # 4 batches per epoch
    assert model.hist_lr == pytest.approx([0.1 * 0.5 ** 4, 0.1 * 0.5 ** 8])


def test_train_is_reproducible(xy_data):
    x, y = xy_data
    m1, m2 = _model(dropout=0.1), _model(dropout=0.1)
    set_seed(1)
    m1.train(x, y, epochs=2, batch_size=16, shuffle=True)
    set_seed(1)
    m2.train(x, y, epochs=2, batch_size=16, shuffle=True)
    assert m1.hist_losses == m2.hist_losses
    np.testing.assert_array_equal(m1.predict(x), m2.predict(x))


def test_sample_testing(xy_data):
    x, y = xy_data
    model = _model()
    model.set_sample_testing(2, x[:16], y[:16])
    model.train(x, y, epochs=4, batch_size=16, shuffle=False)
    assert model.test_epochs == [0, 1, 3]  # First epoch, then every 2 epochs
    assert len(model.test_losses) == 3

    # Test set is scaled once; last test loss is the loss of the final model on it
    x_test = torch.tensor(model.x_scaler.transform(x[:16]), dtype=torch.float32)
    y_test = torch.tensor(model.y_scaler.transform(y[:16]), dtype=torch.float32)
    model.base_model.eval()
    with torch.no_grad():
        loss = model.loss(model.base_model(x_test), y_test).item()
    assert model.test_losses[-1] == pytest.approx(loss)


def test_sample_testing_invalid():
    model = _model()
    with pytest.raises(ValueError, match="Invalid test data"):
        model.set_sample_testing(1, x_test=np.zeros((2, 2)), y_test=None)
    model.set_sample_testing(None)
    assert model.epoch_sampling is None


@pytest.mark.xfail(strict=True, reason="sample_test() overwrites self.x_test/y_test with their scaled tensors at "
                   "epoch 0, so a second train() call scales the test set a second time")
def test_sample_testing_retrain(xy_data):
    x, y = xy_data
    model = _model()
    model.set_sample_testing(1, x[:16], y[:16])
    model.train(x, y, epochs=1, batch_size=16, shuffle=False)
    model.train(x, y, epochs=1, batch_size=16, shuffle=False)
    x_test = torch.tensor(model.x_scaler.transform(x[:16]), dtype=torch.float32)
    y_test = torch.tensor(model.y_scaler.transform(y[:16]), dtype=torch.float32)
    model.base_model.eval()
    with torch.no_grad():
        loss = model.loss(model.base_model(x_test), y_test).item()
    assert model.test_losses[-1] == pytest.approx(loss)


def test_predict(trained_model, xy_data):
    x, _ = xy_data
    pred = trained_model.predict(x[:10])
    assert isinstance(pred, np.ndarray) and pred.shape == (10, 1)

    y_scaled = trained_model.predict_on_scaled(trained_model.scale_inputs(x[:10]))
    assert y_scaled.dtype == np.float32
    np.testing.assert_allclose(pred, trained_model.scaleback_outputs(y_scaled))
    np.testing.assert_array_equal(trained_model.predict(x[:10]), pred)  # eval mode: deterministic


def test_predict_ignores_dropout(xy_data):
    x, y = xy_data
    model = _model(dropout=0.5)
    model.train(x, y, epochs=1, batch_size=16, shuffle=False)
    np.testing.assert_array_equal(model.predict(x), model.predict(x))


def test_save_and_load(trained_model, xy_data, tmp_path):
    x, _ = xy_data
    folder = tmp_path / "model"
    trained_model.save(folder)
    x_file, y_file = scaler_files(folder)
    for f in [folder / "topology.json", folder / "weights.pt", x_file, y_file]:
        assert f.exists()

    loaded = load_model(folder)
    assert isinstance(loaded, TorchMultiLayerPerceptron)
    assert loaded.topology == trained_model.topology
    assert loaded.is_scaled
    np.testing.assert_allclose(loaded.predict(x), trained_model.predict(x), rtol=1e-6)


def test_load_model_without_scalers(trained_model, tmp_path):
    trained_model.save(tmp_path)
    for f in scaler_files(tmp_path):
        f.unlink()
    loaded = load_model(tmp_path)
    assert not loaded.is_scaled
    for p1, p2 in zip(loaded.base_model.parameters(), trained_model.base_model.parameters(), strict=True):
        torch.testing.assert_close(p1, p2)


def test_load_model_missing_folder(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        load_model(tmp_path / "nowhere")


def test_diagnose_gradients(trained_model, xy_data):
    x, y = xy_data
    stats = trained_model.diagnose_gradients(x, y, batch_size=32, use_dropout=False)
    expected_names = [name for name, _ in trained_model.base_model.named_parameters()]
    assert list(stats) == expected_names  # 3 linear layers x (weight, bias)
    assert len(stats) == 6
    for s in stats.values():
        assert set(s) == {'mean_abs', 'std', 'norm', 'max_abs'}
        assert 0.0 <= s['mean_abs'] <= s['max_abs'] <= s['norm'] + 1e-12
        assert s['std'] >= 0.0

    # Without dropout, the diagnostics are reproducible
    assert trained_model.diagnose_gradients(x, y, batch_size=32, use_dropout=False) == stats


def test_diagnose_gradients_matches_manual_backward(trained_model, xy_data):
    x, y = xy_data
    stats = trained_model.diagnose_gradients(x, y, batch_size=8, use_dropout=False)
    out_weight = trained_model.base_model[-1].weight
    expected = out_weight.grad.detach()
    name = [n for n, p in trained_model.base_model.named_parameters() if p is out_weight][0]
    assert stats[name]['norm'] == pytest.approx(expected.norm().item())
    assert stats[name]['max_abs'] == pytest.approx(expected.abs().max().item())


def test_diagnose_gradients_requires_setup(xy_data):
    x, y = xy_data
    model = TorchMultiLayerPerceptron(_topology(), device=CPU)
    with pytest.raises(ValueError, match="Set loss and optimizer"):
        model.diagnose_gradients(x, y)


def _fitted_model(xy_data, dropout=0.0):
    """ Fresh model with its scalers fitted, without training """
    x, y = xy_data
    model = _model(dropout)
    model.x_scaler.fit(x)
    model.y_scaler.fit(y)
    return model


def test_diagnose_gradients_with_dropout_uses_train_mode(xy_data):
    x, y = xy_data
    model = _fitted_model(xy_data, dropout=0.2)
    model.base_model.eval()
    stats = model.diagnose_gradients(x, y, batch_size=16, use_dropout=True)
    assert model.base_model.training
    assert len(stats) == 6


def test_diagnose_gradients_skips_frozen_parameters(xy_data):
    x, y = xy_data
    model = _fitted_model(xy_data)
    name, param = next(iter(model.base_model.named_parameters()))
    param.requires_grad_(False)  # Never gets a .grad
    stats = model.diagnose_gradients(x, y, batch_size=16, use_dropout=False)
    assert name not in stats and len(stats) == 5


def test_set_seed():
    set_seed(123)
    a = (np.random.rand(), torch.rand(1).item())
    set_seed(123)
    b = (np.random.rand(), torch.rand(1).item())
    assert a == b
