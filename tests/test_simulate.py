import pandas as pd

from telecomguard.simulate import simulate


def test_same_seed_gives_same_data():
    first, second = simulate(2_000, 1_000, seed=1), simulate(2_000, 1_000, seed=1)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)


def test_sizes_order_and_ids(data):
    for frame, size in zip(data, (12_000, 6_000)):
        assert len(frame) == size
        assert frame["timestamp"].is_monotonic_increasing
        assert frame.iloc[:, 0].is_unique
        assert not frame.isna().any().any()


def test_every_fraud_type_exists(data):
    calls, money = data
    assert set(calls["fraud_type"]) == {
        "none", "irsf", "sms_spam", "sim_swap", "stolen_sim", "fraud_ring",
    }  # fmt: skip
    assert set(money["fraud_type"]) == {"none", "mobile_money_fraud", "fraud_ring"}


def test_labels_are_consistent(data):
    for frame in data:
        fraud = frame["fraud_flag"] == 1
        assert (fraud == (frame["fraud_type"] != "none")).all()
        assert (fraud == (frame["incident_id"] > 0)).all()
        assert 0.005 < fraud.mean() < 0.08


def test_no_single_column_gives_fraud_away(data):
    calls = data[0]
    legitimate = calls[calls["fraud_flag"] == 0]
    assert (legitimate["country_code"] != "MA").any()
    assert legitimate["roaming_flag"].any()


def test_both_streams_share_the_same_accounts(data):
    calls, money = data
    assert len(set(calls["caller_id"]) & set(money["user_id"])) > 50
