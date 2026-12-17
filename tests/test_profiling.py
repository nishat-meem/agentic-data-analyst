import pandas as pd

from app.data_prep.profiling import consistency_report, dataset_summary


def test_fixture_is_consistent_except_tolerated_issues(clean_sample: pd.DataFrame) -> None:
    report = consistency_report(clean_sample)

    assert report.is_normalizable
    assert report.blocking_issues == {}
    assert report.product_ids_with_multiple_names == {
        "TEC-AC-3002": ["USB Flash Drive 8 GB", "USB Flash Drive 8GB"]
    }
    assert report.duplicate_line_items == 1  # the repeated paper line in CA-2016-100004


def test_order_with_two_customers_is_blocking(clean_sample: pd.DataFrame) -> None:
    second_line_of_order = clean_sample.index[clean_sample["order_id"] == "CA-2016-100002"][1]
    # Move that line to another existing customer (all customer fields, so only the order
    # conflicts, not the customer).
    customer_cols = ["customer_id", "customer_name", "segment"]
    alice = clean_sample.loc[clean_sample["customer_id"] == "AA-10001", customer_cols].iloc[0]
    clean_sample.loc[second_line_of_order, customer_cols] = alice.to_numpy()

    report = consistency_report(clean_sample)

    assert not report.is_normalizable
    assert report.blocking_issues == {"order.customer_id": 1}


def test_customer_with_two_segments_is_blocking(clean_sample: pd.DataFrame) -> None:
    clean_sample.loc[clean_sample["customer_id"] == "DD-10004", "segment"] = ["Corporate"] + [
        "Consumer"
    ] * (int((clean_sample["customer_id"] == "DD-10004").sum()) - 1)

    assert consistency_report(clean_sample).blocking_issues == {"customer.segment": 1}


def test_state_in_two_regions_is_blocking(clean_sample: pd.DataFrame) -> None:
    first_seattle = clean_sample.index[clean_sample["city"] == "Seattle"][0]
    clean_sample.loc[first_seattle, "region"] = "Central"

    blocking = consistency_report(clean_sample).blocking_issues

    assert blocking["state.region"] == 1


def test_dataset_summary(clean_sample: pd.DataFrame) -> None:
    summary = dataset_summary(clean_sample)

    assert summary["rows"] == 30
    assert summary["order_date_range"] == ("2016-01-15", "2017-12-20")
    assert summary["rows_per_year"] == {2016: 14, 2017: 16}
    assert summary["unique"]["order_id"] == 14
    assert summary["unique"]["customer_id"] == 4
    assert summary["unique"]["product_id"] == 7
    assert summary["unique"]["region"] == 4
    assert summary["totals"] == {"sales": 4635.0, "profit": 431.0, "quantity": 62}
    assert summary["missing_postal_codes"] == 0
