"""Tests for global-mode policy output shaping (vy/wz scale + limits)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(rel):
    return (ROOT / rel).read_text(encoding='utf-8')


def test_adaptive_node_declares_shaping_params_with_legacy_defaults():
    text = _read('rl_nav_controller/rl_nav_controller_adaptive.py')
    assert "declare_parameter('lateral_velocity_scale', 0.6)" in text
    assert "declare_parameter('lateral_velocity_limit', 0.0)" in text
    assert "declare_parameter('angular_velocity_scale', 1.0)" in text
    assert "declare_parameter('angular_velocity_limit', 0.0)" in text
    assert "declare_parameter('backward_velocity_limit', 0.1)" in text
    assert 'add_on_set_parameters_callback(self._on_shaping_parameter_update)' in text
    assert 'def _on_shaping_parameter_update(self, params):' in text


def test_global_and_stairs_generate_cmd_vel_use_shaping_params():
    adaptive_text = _read('rl_nav_controller/rl_nav_controller_adaptive.py')
    stairs_text = _read('rl_nav_controller/rl_nav_controller_stairs.py')
    for text in (adaptive_text, stairs_text):
        assert 'cmd[1].item() * self.cmd_vel_ratio * self.lateral_velocity_scale' in text
        assert 'cmd[2].item() * self.cmd_vel_ratio * self.angular_velocity_scale' in text
        assert 'self._apply_lateral_angular_limits(filt_model)' in text
        assert 'self._limit_backward_velocity(filt_model)' in text


def test_launch_and_global_profile_expose_shaping_params():
    launch_text = _read('launch/sru_global.launch.py')
    stairs_launch_text = _read('launch/rl_nav_controller_stairs.launch.py')
    config_text = _read('config/global.yaml')
    for name, default in (
        ('lateral_velocity_scale', '0.6'),
        ('lateral_velocity_limit', '0.0'),
        ('angular_velocity_scale', '1.0'),
        ('angular_velocity_limit', '0.0'),
    ):
        assert f"'{name}', default_value='{default}'" in launch_text
        assert f"'{name}': PythonExpression" in launch_text
        assert f"arg('{name}', '{default}'" in stairs_launch_text
        assert f"'{name}': _float('{name}')" in stairs_launch_text
        assert f'{name}: {default}' in config_text


def _make_node(**attrs):
    pytest.importorskip('rclpy')
    import types

    if 'onnxruntime' not in sys.modules:
        ort = types.ModuleType('onnxruntime')
        ort.InferenceSession = object
        ort.get_available_providers = lambda: []
        ort.SessionOptions = object
        ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=0)
        sys.modules['onnxruntime'] = ort

    package_root = str(ROOT)
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

    from rl_nav_controller.rl_nav_controller_adaptive import NavigationPolicyNode

    node = object.__new__(NavigationPolicyNode)
    node.lateral_velocity_scale = 0.6
    node.lateral_velocity_limit = 0.0
    node.angular_velocity_scale = 1.0
    node.angular_velocity_limit = 0.0
    node.backward_velocity_limit = 0.1
    node.get_logger = lambda: SimpleNamespace(warn=lambda *a, **k: None)
    for key, value in attrs.items():
        setattr(node, key, value)
    return node


def test_lateral_angular_and_backward_limits_clamp_independently():
    node = _make_node(lateral_velocity_limit=0.2, angular_velocity_limit=0.35)
    import numpy as np

    out = node._apply_lateral_angular_limits(np.array([1.0, 0.9, -0.8]))
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(0.2)
    assert out[2] == pytest.approx(-0.35)
    # 0 disables the limits
    node.lateral_velocity_limit = 0.0
    node.angular_velocity_limit = 0.0
    out = node._apply_lateral_angular_limits(np.array([1.0, 0.9, -0.8]))
    assert out[1] == pytest.approx(0.9)
    assert out[2] == pytest.approx(-0.8)
    out = node._limit_backward_velocity(np.array([-0.5, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.1)


def test_online_parameter_update_validates_and_applies():
    node = _make_node()
    ok = node._on_shaping_parameter_update([
        SimpleNamespace(name='lateral_velocity_scale', value=0.2),
        SimpleNamespace(name='angular_velocity_scale', value=0.3),
        SimpleNamespace(name='lateral_velocity_limit', value=0.25),
        SimpleNamespace(name='angular_velocity_limit', value=0.5),
        SimpleNamespace(name='backward_velocity_limit', value=0.05),
    ])
    assert ok.successful
    assert node.lateral_velocity_scale == pytest.approx(0.2)
    assert node.angular_velocity_scale == pytest.approx(0.3)
    assert node.lateral_velocity_limit == pytest.approx(0.25)
    assert node.angular_velocity_limit == pytest.approx(0.5)
    assert node.backward_velocity_limit == pytest.approx(0.05)

    bad = node._on_shaping_parameter_update([
        SimpleNamespace(name='angular_velocity_scale', value=-1.0),
    ])
    assert not bad.successful
    assert node.angular_velocity_scale == pytest.approx(0.3)
