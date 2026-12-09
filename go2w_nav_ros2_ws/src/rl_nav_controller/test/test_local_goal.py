from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_local_launch_uses_single_goal_entrypoint():
    text = (ROOT / 'launch' / 'sru_local.launch.py').read_text(encoding='utf-8')
    assert "executable='rl_nav_controller'" in text
    assert "'goal_frame_mode'" in text
    assert "default_value='base'" in text
    assert "default_value='/camera/depth/image_rect_raw'" in text


def test_local_launch_exposes_external_arrival_option():
    text = (ROOT / 'launch' / 'sru_local.launch.py').read_text(encoding='utf-8')
    assert "'goal_arrive_mode'" in text
    assert "default_value='internal'" in text
    assert 'external_arrive_topic' not in text


def test_local_launch_exposes_near_goal_alignment_options():
    text = (ROOT / 'launch' / 'sru_local.launch.py').read_text(encoding='utf-8')
    assert "'near_goal_align_enable'" in text
    assert "'near_goal_align_radius'" in text
    assert "default_value='0.15'" in text
    assert "'near_goal_align_exit_radius'" in text


def test_local_profile_declares_vln_defaults():
    text = (ROOT / 'config' / 'local.yaml').read_text(encoding='utf-8')
    assert 'goal_frame_mode: base' in text
    assert 'base_goal_arrive_threshold: 0.10' in text
    assert 'goal_arrive_mode: internal' in text
    assert 'external_arrive_topic' not in text
    assert 'depth_topic: /camera/depth/image_rect_raw' in text
    assert 'near_goal_align_radius: 0.15' in text
    assert 'near_goal_align_exit_radius: 0.20' in text


def test_local_launch_and_profile_expose_soft_start():
    launch_text = (ROOT / 'launch' / 'sru_local.launch.py').read_text(encoding='utf-8')
    config_text = (ROOT / 'config' / 'local.yaml').read_text(encoding='utf-8')
    assert "'soft_start_enable'" in launch_text
    assert "'soft_start_linear_accel'" in launch_text
    assert "'soft_start_lateral_accel'" in launch_text
    assert 'soft_start_enable: true' in config_text
    assert 'soft_start_linear_accel: 1.0' in config_text
    assert 'soft_start_lateral_accel: 0.6' in config_text
