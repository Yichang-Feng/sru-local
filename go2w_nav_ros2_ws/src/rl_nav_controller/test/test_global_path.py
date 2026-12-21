from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_global_launch_uses_stairs_entrypoint():
    text = (ROOT / 'launch' / 'sru_global.launch.py').read_text(encoding='utf-8')
    assert "executable='rl_nav_controller_stairs'" in text
    assert "'path_topic'" in text
    assert "'status_topic'" in text
    assert "'switch_mode'" in text
    assert "'enable_stairs_mode'" in text
    assert "'terminal_align_enter_dist'" in text


def test_global_profile_declares_path_and_status_topics():
    text = (ROOT / 'config' / 'global.yaml').read_text(encoding='utf-8')
    assert 'path_topic: /global_path' in text
    assert 'status_topic: /local_planner/status' in text
    assert 'switch_mode: corner_dist' in text
    assert 'segment_arrive_threshold: 0.45' in text


def test_global_launch_and_profile_expose_backward_velocity_limit():
    launch_text = (ROOT / 'launch' / 'sru_global.launch.py').read_text(encoding='utf-8')
    config_text = (ROOT / 'config' / 'global.yaml').read_text(encoding='utf-8')
    adaptive_text = (ROOT / 'rl_nav_controller' / 'rl_nav_controller_adaptive.py').read_text(encoding='utf-8')
    stairs_text = (ROOT / 'rl_nav_controller' / 'rl_nav_controller_stairs.py').read_text(encoding='utf-8')
    assert "'backward_velocity_limit'" in launch_text
    assert "default_value='0.1'" in launch_text
    assert "'backward_velocity_limit':" in launch_text
    assert 'backward_velocity_limit: 0.1' in config_text
    assert "declare_parameter('backward_velocity_limit', 0.1)" in adaptive_text
    assert '_limit_backward_velocity(filt_model)' in adaptive_text
    assert '_limit_backward_velocity(filt_model)' in stairs_text


def test_adaptive_backward_velocity_limit_clamps_reverse_only():
    pytest.importorskip('rclpy')
    pytest.importorskip('geometry_msgs')
    import os
    import sys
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
    node.backward_velocity_limit = 0.1

    out = node._limit_backward_velocity(np.array([0.8, 0.0, 0.0]))
    assert out[0] == pytest.approx(0.8)
    out = node._limit_backward_velocity(np.array([-0.6, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.1)
    out = node._limit_backward_velocity(np.array([-0.05, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.05)

    node.backward_velocity_limit = 0.0
    out = node._limit_backward_velocity(np.array([-0.6, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.6)


def test_global_defaults_match_tested_best_parameters():
    """Global-mode defaults must match the field-verified start_nav.sh best params."""
    launch_text = (ROOT / 'launch' / 'sru_global.launch.py').read_text(encoding='utf-8')
    config_text = (ROOT / 'config' / 'global.yaml').read_text(encoding='utf-8')
    adaptive_text = (ROOT / 'rl_nav_controller' / 'rl_nav_controller_adaptive.py').read_text(encoding='utf-8')
    assert "'adaptive_mode', default_value='curvature_only'" in launch_text
    assert "'report_failure', default_value='true'" in launch_text
    assert "'min_depth', default_value='0.15'" in launch_text
    assert "'door_speed_boost', default_value='0.0'" in launch_text
    assert 'adaptive_mode: curvature_only' in config_text
    assert 'report_failure: true' in config_text
    assert 'min_depth: 0.15' in config_text
    assert 'door_speed_boost: 0.0' in config_text
    assert "declare_parameter('adaptive_mode', 'curvature_only')" in adaptive_text
    assert "declare_parameter('door_speed_boost', 0.0)" in adaptive_text
