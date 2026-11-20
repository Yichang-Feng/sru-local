from pathlib import Path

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
    assert 'segment_arrive_threshold: 0.20' in text
