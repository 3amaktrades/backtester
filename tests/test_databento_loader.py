"""The downloader must never spend money without approval. Uses a fake client."""
import pandas as pd
import pytest

from backtester.data import databento_loader as dl
from backtester.data.store import load_bars


class FakeStore:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def to_df(self):
        idx = pd.date_range(pd.Timestamp(self.a, tz="UTC") + pd.Timedelta("14h"), periods=5, freq="1s", name="ts_event")
        return pd.DataFrame({"rtype": 32, "publisher_id": 1, "instrument_id": 42, "open": 1.0, "high": 2.0,
                             "low": 0.5, "close": 1.5, "volume": 3, "symbol": "NQ.v.0"}, index=idx)


class FakeClient:
    def __init__(self, price):
        self.price = price
        self.downloads = 0
        client = self

        class M:
            def get_cost(self, **kw):
                assert kw["stype_in"] == "continuous" and kw["dataset"] == "GLBX.MDP3"
                return client.price

        class T:
            def get_range(self, **kw):
                client.downloads += 1
                return FakeStore(kw["start"], kw["end"])

        self.metadata, self.timeseries = M(), T()


def req():
    return dl.DownloadRequest(["NQ"], "ohlcv-1s", "2024-01-01", "2024-03-01")


def test_refuses_without_approval(tmp_path):
    c = FakeClient(3.0)
    with pytest.raises(dl.CostNotApproved):
        dl.download(req(), client=c, base_dir=tmp_path)
    assert c.downloads == 0


def test_declined_confirmation(tmp_path):
    c = FakeClient(3.0)
    asked = []
    with pytest.raises(dl.CostNotApproved):
        dl.download(req(), client=c, base_dir=tmp_path, confirm=lambda cost: asked.append(cost) or False)
    assert asked == [3.0] and c.downloads == 0   # one quote for the whole span


def test_max_cost_cap(tmp_path):
    c = FakeClient(3.0)
    with pytest.raises(dl.CostNotApproved):
        dl.download(req(), client=c, base_dir=tmp_path, max_cost=2.0)
    dirs = dl.download(req(), client=c, base_dir=tmp_path, max_cost=3.0)
    assert c.downloads == 2
    bars = load_bars(dirs["NQ"])
    assert len(bars) == 10 and "instrument_id" in bars.columns
    # cached: a second call neither quotes nor downloads
    c2 = FakeClient(1000.0)
    dl.download(req(), client=c2, base_dir=tmp_path)
    assert c2.downloads == 0


def test_retries_dropped_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    c = FakeClient(3.0)
    real = c.timeseries.get_range
    fails = [ConnectionResetError("reset"), ConnectionResetError("reset")]

    def flaky(**kw):
        if fails:
            raise fails.pop()
        return real(**kw)

    c.timeseries.get_range = flaky
    dl.download(req(), client=c, base_dir=tmp_path, max_cost=3.0)
    assert c.downloads == 2


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DATABENTO_API_KEY"):
        dl._client()


def test_continuous_symbol():
    assert dl.continuous_symbol("NQ") == "NQ.v.0"
    assert dl.continuous_symbol("ES", "c") == "ES.c.0"


def test_retry_survives_server_504(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)

    class BentoServerError(Exception):
        pass

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise BentoServerError("504 The remote gateway timed out.")
        return "ok"

    assert dl._retry(flaky) == "ok"
    assert len(calls) == 3


def test_retry_does_not_hide_real_errors():
    with pytest.raises(ValueError):
        dl._retry(lambda: (_ for _ in ()).throw(ValueError("bad symbol")))
