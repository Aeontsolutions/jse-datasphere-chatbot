"""The financial table is shared with the document pipeline, which writes rows
that fast chat must not read (no `item`) or cannot label (quarters)."""

import re
from unittest.mock import MagicMock, patch

import pytest

from app.financial_utils import FinancialDataManager
from app.models import FinancialDataFilters

TABLE = "`proj.ds.tbl`"


@pytest.fixture
def manager():
    with patch.object(FinancialDataManager, "__init__", lambda self: None):
        mgr = FinancialDataManager()
    mgr.project_id, mgr.dataset, mgr.table = "proj", "ds", "tbl"
    mgr.bq_client = MagicMock()
    mgr.bq_client.query.return_value.result.return_value = []
    return mgr


def _assert_filtered(sql):
    reads = sql.count(TABLE)
    filtered = len(
        re.findall(
            re.escape(TABLE)
            + r" WHERE item IS NOT NULL AND \(period_quarter IS NULL OR period_quarter = 'FY'\)",
            sql,
        )
    )
    assert reads == filtered >= 1, sql


@pytest.mark.unit
class TestReadableRows:
    def test_query_data_reads_only_annual_rows_with_a_figure(self, manager):
        manager.query_data(FinancialDataFilters(symbols=["GK"], years=["2025"]))
        _assert_filtered(manager.bq_client.query.call_args[0][0])

    def test_all_metadata_queries_use_the_same_filter(self, manager):
        manager.load_metadata_from_bigquery()
        calls = manager.bq_client.query.call_args_list
        assert len(calls) >= 13
        for call in calls:
            _assert_filtered(call[0][0])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("query", ["GK revenue 2027", "GK full balance sheet 2027"])
    async def test_empty_result_does_not_blame_the_company(self, manager, query):
        manager.use_dspy = False
        manager.dspy_response_formatter = None
        manager.model = None
        manager.metadata = None
        text = await manager.format_response([], query, "")
        assert "does not mean that the company has not reported it" in text
