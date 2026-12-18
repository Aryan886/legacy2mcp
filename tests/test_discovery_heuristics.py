import pytest

from legacy2mcp.discovery.heuristics import WRITE_VERB_PREFIXES, looks_like_write

# State-changing operations in Salesforce's Partner WSDL that used to match no
# prefix and so stayed exposed with allow_write_operations: false (#241).
SALESFORCE_WRITES = [
    "sendEmail",
    "resetPassword",
    "merge",
    "upsert",
    "undelete",
    "emptyRecycleBin",
    "invalidateSessions",
    "process",
    "convertLead",
]


@pytest.mark.parametrize("name", SALESFORCE_WRITES)
def test_salesforce_state_changing_operations_look_like_writes(name):
    assert looks_like_write(name)


@pytest.mark.parametrize("name", [n.upper() for n in SALESFORCE_WRITES])
def test_write_check_ignores_case(name):
    assert looks_like_write(name)


@pytest.mark.parametrize("name", ["getUserInfo", "query", "queryMore", "search", "describeSObjects", "retrieve", "getServerTimestamp", "ListRecords"])
def test_read_operations_are_still_reads(name):
    assert not looks_like_write(name)


def test_new_prefixes_are_in_the_shared_list():
    for prefix in ("send", "reset", "merge", "upsert", "undelete", "empty", "invalidate", "process", "convert"):
        assert prefix in WRITE_VERB_PREFIXES
