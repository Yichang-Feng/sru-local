"""Tests for the fixed initial LSTM hidden state used by new tasks."""

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'deployment_policies' / 'fixed_hidden_state.npz'

if 'onnxruntime' not in sys.modules:
    ort = types.ModuleType('onnxruntime')
    ort.InferenceSession = object
    ort.get_available_providers = lambda: []
    ort.SessionOptions = object
    ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=0)
    sys.modules['onnxruntime'] = ort

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_nav_controller.rl_nav_controller_adaptive import (  # noqa: E402
    LSTM_HIDDEN_DIM, LearningModel)


def _bare_model():
    model = object.__new__(LearningModel)
    model._h_state = np.zeros((1, 1, LSTM_HIDDEN_DIM), dtype=np.float32)
    model._c_state = np.zeros((1, 1, LSTM_HIDDEN_DIM), dtype=np.float32)
    model._fixed_h_state = None
    model._fixed_c_state = None
    return model


def test_fixed_hidden_state_asset_is_valid():
    assert ASSET.is_file()
    data = np.load(ASSET)
    assert data['h'].shape == (1, 1, LSTM_HIDDEN_DIM)
    assert data['c'].shape == (1, 1, LSTM_HIDDEN_DIM)
    assert data['h'].dtype == np.float32
    assert data['c'].dtype == np.float32
    assert np.isfinite(data['h']).all()
    assert np.isfinite(data['c']).all()
    # Must be a non-zero prior, otherwise it is equivalent to the old reset.
    assert np.linalg.norm(data['h']) > 0.1
    assert np.linalg.norm(data['c']) > 0.1


def test_reset_restores_fixed_state_instead_of_zeros(tmp_path):
    h = np.arange(512, dtype=np.float32).reshape(1, 1, 512) / 100.0
    c = -np.arange(512, dtype=np.float32).reshape(1, 1, 512) / 200.0
    path = tmp_path / 'fixed.npz'
    np.savez(path, h=h, c=c)

    model = _bare_model()
    assert model.has_fixed_hidden_state() is False
    assert model.load_fixed_hidden_state(str(path)) is True
    assert model.has_fixed_hidden_state() is True

    # Dirty the live state, then reset: must return to the fixed vector.
    model._h_state[:] = 7.0
    model._c_state[:] = -7.0
    model.reset_hidden_state()
    assert np.array_equal(model._h_state, h)
    assert np.array_equal(model._c_state, c)
    # Reset must copy, not alias the stored fixed state.
    model._h_state[:] = 1.0
    model.reset_hidden_state()
    assert np.array_equal(model._h_state, h)


def test_reset_without_fixed_state_stays_zero():
    model = _bare_model()
    model._h_state[:] = 3.0
    model._c_state[:] = 4.0
    model.reset_hidden_state()
    assert np.array_equal(model._h_state, np.zeros_like(model._h_state))
    assert np.array_equal(model._c_state, np.zeros_like(model._c_state))


def test_invalid_fixed_state_falls_back_to_zero(tmp_path):
    bad = tmp_path / 'bad.npz'
    np.savez(bad, h=np.zeros((1, 1, 10), np.float32),
             c=np.zeros((1, 1, 10), np.float32))
    model = _bare_model()
    assert model.load_fixed_hidden_state(str(bad)) is False
    assert model.has_fixed_hidden_state() is False
    model._h_state[:] = 1.0
    model.reset_hidden_state()
    assert np.array_equal(model._h_state, np.zeros_like(model._h_state))

    assert model.load_fixed_hidden_state(str(tmp_path / 'missing.npz')) is False
    assert model.has_fixed_hidden_state() is False


def test_node_launch_and_config_expose_fixed_hidden_state():
    adaptive = (ROOT / 'rl_nav_controller' / 'rl_nav_controller_adaptive.py').read_text(
        encoding='utf-8')
    assert "declare_parameter('use_fixed_hidden_state', True)" in adaptive
    assert "declare_parameter('fixed_hidden_state_path', '')" in adaptive
    assert 'fixed_hidden_state_path=fixed_hidden_state_path' in adaptive

    launch = (ROOT / 'launch' / 'sru_global.launch.py').read_text(encoding='utf-8')
    assert "'use_fixed_hidden_state', default_value='true'" in launch
    assert "'fixed_hidden_state_path', default_value=''" in launch
    assert "'use_fixed_hidden_state': PythonExpression" in launch
    assert "'fixed_hidden_state_path': LaunchConfiguration" in launch

    stairs_launch = (ROOT / 'launch' / 'rl_nav_controller_stairs.launch.py').read_text(
        encoding='utf-8')
    assert "arg('use_fixed_hidden_state', 'true'" in stairs_launch
    assert "'use_fixed_hidden_state': _bool('use_fixed_hidden_state')" in stairs_launch

    config = (ROOT / 'config' / 'global.yaml').read_text(encoding='utf-8')
    assert 'use_fixed_hidden_state: true' in config
    assert "fixed_hidden_state_path: ''" in config

    setup = (ROOT / 'setup.py').read_text(encoding='utf-8')
    assert "glob('deployment_policies/*.npz')" in setup
