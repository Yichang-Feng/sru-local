"""Tests for dual RealSense depth-topic compatibility (single/double camera namespace)."""

import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from rl_nav_controller import constants  # noqa: E402

SINGLE = '/camera/depth/image_rect_raw'
NESTED = '/camera/camera/depth/image_rect_raw'


def test_candidates_pair_both_realsense_topics():
    assert constants.depth_topic_candidates(SINGLE) == [SINGLE, NESTED]
    assert constants.depth_topic_candidates(NESTED) == [NESTED, SINGLE]


def test_candidates_keep_custom_topic_only():
    assert constants.depth_topic_candidates('/zed/zed_node/depth/depth_registered') == [
        '/zed/zed_node/depth/depth_registered'
    ]


def test_nodes_subscribe_primary_and_fallback_topics():
    for name in ('rl_nav_controller.py', 'rl_nav_controller_adaptive.py'):
        text = (PACKAGE_ROOT / 'rl_nav_controller' / name).read_text(encoding='utf-8')
        assert 'def _setup_depth_subscriptions(self):' in text, name
        assert 'constants.depth_topic_candidates(self.depth_topic)' in text, name
        assert 'def depth_callback(self, depth_msg: Image, source_topic=None):' in text, name
        assert 'DEPTH_FALLBACK_SWITCH_WINDOW' in text, name


def test_stairs_cli_topic_override_rebuilds_both_subscriptions():
    text = (PACKAGE_ROOT / 'rl_nav_controller' / 'rl_nav_controller_stairs.py').read_text(encoding='utf-8')
    assert 'node._setup_depth_subscriptions()' in text


def test_global_defaults_use_nested_topic_and_best_params():
    launch = (PACKAGE_ROOT / 'launch' / 'sru_global.launch.py').read_text(encoding='utf-8')
    config = (PACKAGE_ROOT / 'config' / 'global.yaml').read_text(encoding='utf-8')
    assert "default_value='/camera/camera/depth/image_rect_raw'" in launch
    assert 'depth_topic: /camera/camera/depth/image_rect_raw' in config
    assert "default_value='curvature_only'" in launch
    assert 'adaptive_mode: curvature_only' in config
    assert "default_value='0.15'" in launch
    assert 'min_depth: 0.15' in config
