from pathlib import Path

from src.utils import io


def test_chinese_json_round_trips_with_a_gbk_system_default(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "ROOT", tmp_path)
    write_text = Path.write_text

    def write_with_system_default(path, text, encoding=None, **kwargs):
        return write_text(path, text, encoding=encoding or "gbk", **kwargs)

    monkeypatch.setattr(Path, "write_text", write_with_system_default)
    # The Chinese fixture intentionally tests UTF-8 file I/O under the simulated GBK default.
    record = {"技能": ["数据分析", "中文写作"]}
    io.write_json(record, "resume.json")

    assert io.read_json("resume.json") == record
    assert "数据分析".encode("utf-8") in (tmp_path / "resume.json").read_bytes()
