from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_local_launch_uses_single_goal_entrypoint():
    text = (ROOT / 'launch' / 'sru_local.launch.py').read_text(encoding='utf-8')
    assert "executable='rl_nav_controller'" in text
    assert "'goal_frame_mode'" in text
    assert "default_value='base'" in text
    assert "default_value='/camera/camera/depth/image_rect_raw'" in text


def test_local_profile_declares_vln_defaults():
    text = (ROOT / 'config' / 'local.yaml').read_text(encoding='utf-8')
    assert 'goal_frame_mode: base' in text
    assert 'base_goal_arrive_threshold: 0.10' in text
    assert 'depth_topic: /camera/camera/depth/image_rect_raw' in text
