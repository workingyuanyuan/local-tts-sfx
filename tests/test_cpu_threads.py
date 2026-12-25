"""config.physical_cores: the number of threads `threads: auto` stands for."""
import os

from local_tts import config


def fake_cpus(monkeypatch, tmp_path, siblings: dict[int, str], allowed=None):
    for cpu, group in siblings.items():
        d = tmp_path / f"cpu{cpu}/topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(group + "\n")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(allowed if allowed is not None else siblings))
    return tmp_path


def test_two_threads_of_a_core_count_once(monkeypatch, tmp_path):
    siblings = {c: f"{c - c % 2}-{c - c % 2 + 1}" for c in range(16)}
    assert config.physical_cores(fake_cpus(monkeypatch, tmp_path, siblings)) == 8


def test_cores_without_smt(monkeypatch, tmp_path):
    assert config.physical_cores(fake_cpus(monkeypatch, tmp_path, {c: str(c) for c in range(24)})) == 24


def test_only_allowed_cpus_count(monkeypatch, tmp_path):
    siblings = {c: f"{c % 4},{c % 4 + 4}" for c in range(8)}
    assert config.physical_cores(fake_cpus(monkeypatch, tmp_path, siblings, allowed={0, 1, 4})) == 2


def test_no_topology_falls_back_to_the_cpus(monkeypatch, tmp_path):
    assert config.physical_cores(fake_cpus(monkeypatch, tmp_path, {}, allowed=range(6))) == 6


def test_empty_topology_falls_back_to_the_cpus(monkeypatch, tmp_path):
    assert config.physical_cores(fake_cpus(monkeypatch, tmp_path, {c: "" for c in range(6)})) == 6


def test_no_affinity_call_falls_back_to_the_cpu_count(monkeypatch, tmp_path):
    def denied(_):
        raise PermissionError
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(os, "sched_getaffinity", denied)
    assert config.physical_cores(tmp_path) == 12
    monkeypatch.delattr(os, "sched_getaffinity")
    assert config.physical_cores(tmp_path) == 12
