import pytest

import phase_agent.persistence.ledger.phase_data_manager as ledger


def make_manager():
    return ledger.PhaseDataManager(
        {"P": ["O3"], "H": {"O3": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]}, "TM_ratio": {"Ni": 1}}
    )


def test_save_streams_without_materializing_complete_json(tmp_path, monkeypatch):
    manager = make_manager()
    path = tmp_path / "ledger.json"
    branch = manager.add_branch(P="O3", H=[[1, 0], [0, 1]], x=1, T="Ni")
    for i in range(2):
        manager.add_structure(branch_id=branch, arrangement=[i])
    encode = ledger.json.JSONEncoder.encode
    tables = (manager.data, manager.data["structures"], manager.data["branches"])

    def bounded_encode(encoder, value):
        assert all(value is not table for table in tables), "whole ledger table encoded at once"
        return encode(encoder, value)

    with monkeypatch.context() as patch:
        patch.setattr(ledger.json.JSONEncoder, "encode", bounded_encode)
        manager.save(path)
    assert ledger.PhaseDataManager.load(path).data == manager.data


def test_digest_failure_preserves_previous_ledger(tmp_path, monkeypatch):
    manager = make_manager()
    path = manager.save(tmp_path / "ledger.json")
    before = path.read_bytes()
    manager.data["changed"] = 1

    def fail(_):
        raise MemoryError("digest interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(ledger, "_data_digest", fail)
        with pytest.raises(MemoryError, match="digest interrupted"):
            manager.save(path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))
    manager.save(path)
    assert ledger.PhaseDataManager.load(path).data == manager.data


def test_interrupted_save_preserves_previous_ledger(tmp_path, monkeypatch):
    manager = make_manager()
    path = tmp_path / "ledger.json"
    manager.save(path)
    before = path.read_bytes()
    manager.data["changed"] = 1

    def fail(data, stream, **kwargs):
        stream.write("partial")
        raise MemoryError()

    monkeypatch.setattr(ledger.json, "dump", fail)
    with pytest.raises(MemoryError):
        manager.save(path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))
