"""Runner lifecycle must not keep closed-session pollers alive across scenes."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

DEMO_DIR = Path(__file__).resolve().parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
import run_benchmark


def test_facade_restarts_and_session_window_expires_between_scenes(tmp_path, monkeypatch):
    catalog = tmp_path / 'catalog.json'
    catalog.write_text('{}')
    out = tmp_path / 'out'
    events = []
    @contextmanager
    def fake_facade(args, cell, cell_dir):
        events.append('start')
        yield cell_dir / 'trace.jsonl'
        events.append('stop')
    def fake_episode(argv, **kwargs):
        assert events[-1] == 'start'
        episode_dir = Path(argv[argv.index('--out-dir') + 1])
        (episode_dir / 'score.json').write_text(json.dumps({'physical_success': True, 'planner_reported_status': 'done'}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(run_benchmark, 'facade_process', fake_facade)
    monkeypatch.setattr(run_benchmark.subprocess, 'run', fake_episode)
    monkeypatch.setattr(run_benchmark.time, 'sleep', lambda seconds: events.append(seconds))
    monkeypatch.setattr(sys, 'argv', ['run_benchmark', '--catalog', str(catalog), '--out', str(out),
                                    '--qwen-url', 'http://model', '--cells', 'onchange', '--episodes', '1'])
    run_benchmark.main()
    assert events == ['start', 'stop', 61.0, 'start', 'stop']
    assert len(json.loads((out / 'summary.json').read_text())['onchange']) == 2
