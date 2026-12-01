"""Tests for the per-index, per-segment diagnostics API."""
from __future__ import annotations

import os
import sqlite3

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from tests.helpers import make_app, make_batch, make_stream

ARROW = "application/vnd.apache.arrow.stream"


@pytest.fixture()
def client(tmp_path):
    app, test_client = make_app(tmp_path)
    with test_client:
        yield test_client


def post(client, lot: str, stream: bytes, **params):
    return client.post(
        f"/lots/{lot}/imports",
        params=params,
        content=stream,
        headers={"content-type": ARROW},
    )


def diagnostics(client, lot: str, import_id: int, index: int):
    return client.get(
        f"/lots/{lot}/imports/{import_id}/index-diagnostics", params={"index": index}
    )


DEMO = [
    # index 0 => 气孔 here
    make_batch(
        ["P-1", "P-2", "P-3"],
        [None, None, None],
        dictionary=["气孔", "砂眼"],
        indices=[0, 1, 0],
    ),
    # index 0 => 缩松 here
    make_batch(["P-4", "P-5"], [None, None], dictionary=["缩松"], indices=[0, 0]),
    # index 0 => 气孔 again; index 1 => 夹渣
    make_batch(
        ["P-6", "P-7"], [None, None], dictionary=["气孔", "夹渣"], indices=[0, 1]
    ),
]


def test_same_index_reports_each_segment_with_its_own_dictionary(client):
    resp = post(client, "LOT-DIAG", make_stream(DEMO))
    assert resp.status_code == 200, resp.text
    import_id = resp.json()["import_id"]

    payload = diagnostics(client, "LOT-DIAG", import_id, 0).json()
    assert payload["available"] is True
    assert payload["reason"] is None
    assert payload["segments"] == [
        # row_no 0 and 2 use index 0 in segment 0
        {"segment_no": 0, "defect_name": "气孔", "defect_code": 1,
         "row_count": 2, "first_row_no": 0},
        {"segment_no": 1, "defect_name": "缩松", "defect_code": 3,
         "row_count": 2, "first_row_no": 3},
        {"segment_no": 2, "defect_name": "气孔", "defect_code": 1,
         "row_count": 1, "first_row_no": 5},
    ]

    # index 1 is only referenced by segments 0 and 2
    payload = diagnostics(client, "LOT-DIAG", import_id, 1).json()
    assert [(s["segment_no"], s["defect_name"], s["defect_code"])
            for s in payload["segments"]] == [(0, "砂眼", 2), (2, "夹渣", 4)]
    assert [s["first_row_no"] for s in payload["segments"]] == [1, 6]


def test_delta_dictionaries_are_interpreted_with_the_merged_dictionary(client):
    schema = pa.schema(
        [("part_no", pa.string()),
         ("defect_name", pa.dictionary(pa.int32(), pa.string()))]
    )
    first = pa.record_batch(
        [
            pa.array(["P-1", "P-2"]),
            pa.DictionaryArray.from_arrays(
                pa.array([0, 1], type=pa.int32()), pa.array(["气孔", "砂眼"])
            ),
        ],
        schema=schema,
    )
    second = pa.record_batch(
        [
            pa.array(["P-3", "P-4"]),
            pa.DictionaryArray.from_arrays(
                pa.array([2, 1], type=pa.int32()), pa.array(["气孔", "砂眼", "缩松"])
            ),
        ],
        schema=schema,
    )
    sink = pa.BufferOutputStream()
    with ipc.new_stream(
        sink, schema, options=ipc.IpcWriteOptions(emit_dictionary_deltas=True)
    ) as writer:
        writer.write_batch(first)
        writer.write_batch(second)

    resp = post(client, "LOT-DELTA", sink.getvalue().to_pybytes())
    assert resp.status_code == 200, resp.text
    import_id = resp.json()["import_id"]

    payload = diagnostics(client, "LOT-DELTA", import_id, 2).json()
    # index 2 exists only after the delta; it means 缩松 in segment 1
    assert payload["segments"] == [
        {"segment_no": 1, "defect_name": "缩松", "defect_code": 3,
         "row_count": 1, "first_row_no": 2}
    ]

    payload = diagnostics(client, "LOT-DELTA", import_id, 0).json()
    assert [(s["segment_no"], s["defect_name"]) for s in payload["segments"]] == [
        (0, "气孔")
    ]


def test_index_pointing_at_null_dictionary_entry_is_counted_with_null_name(client):
    stream = make_stream(
        [
            make_batch(
                ["P-1", "P-2", "P-3", "P-4"],
                [None, None, None, None],
                dictionary=["气孔", None, "砂眼"],
                indices=[0, 1, None, 1],
            )
        ]
    )
    resp = post(client, "LOT-NULLDICT", stream)
    assert resp.status_code == 200, resp.text
    import_id = resp.json()["import_id"]

    payload = diagnostics(client, "LOT-NULLDICT", import_id, 1).json()
    assert payload["available"] is True
    # NULL *indices* (missing defect) are not counted; an index pointing at a
    # NULL dictionary entry is, with null name and null code.
    assert payload["segments"] == [
        {"segment_no": 0, "defect_name": None, "defect_code": None,
         "row_count": 2, "first_row_no": 1}
    ]


def test_unreferenced_index_returns_an_empty_list(client):
    resp = post(client, "LOT-NOIDX", make_stream(DEMO))
    assert resp.status_code == 200
    payload = diagnostics(client, "LOT-NOIDX", resp.json()["import_id"], 7).json()
    assert payload["available"] is True
    assert payload["segments"] == []
    assert payload["reason"] == "index_not_referenced"


def test_plain_string_stream_says_it_has_no_indices(client):
    stream = make_stream([make_batch(["P-1", "P-2"], ["气孔", None])])
    resp = post(client, "LOT-STR", stream)
    assert resp.status_code == 200, resp.text
    payload = diagnostics(client, "LOT-STR", resp.json()["import_id"], 0).json()
    assert payload["available"] is False
    assert payload["reason"] == "no_dictionary_indices"
    assert "string" in payload["detail"]
    assert payload["segments"] == []


def test_legacy_import_without_retained_diagnostics_says_so(client):
    """An import committed before the upgrade has no index diagnostics."""
    payload = post(client, "LOT-LEGACY", make_stream(DEMO)).json()
    import_id = payload["import_id"]

    db = sqlite3.connect(os.environ["CASTING_DB_PATH"])
    try:
        db.execute(
            "UPDATE import_record SET index_diagnostics_retained = 0,"
            " defect_encoding = NULL WHERE import_id = ?",
            (import_id,),
        )
        db.commit()
    finally:
        db.close()

    answer = diagnostics(client, "LOT-LEGACY", import_id, 0).json()
    assert answer["available"] is False
    assert answer["reason"] == "legacy_import_without_diagnostics"
    assert answer["segments"] == []


def test_failed_and_staging_imports_are_not_queryable(client):
    good = post(client, "LOT-STATE", make_stream(DEMO)).json()
    db = sqlite3.connect(os.environ["CASTING_DB_PATH"])
    try:
        cur = db.execute(
            "INSERT INTO import_record(lot_no, version, status, created_at)"
            " VALUES ('LOT-STATE', 99, 'staging', 'now')"
        )
        staging_id = cur.lastrowid
        db.execute(
            "INSERT INTO import_record(lot_no, version, status, created_at)"
            " VALUES ('LOT-STATE', 100, 'failed', 'now')"
        )
        failed_id = db.execute("SELECT MAX(import_id) FROM import_record").fetchone()[0]
        db.commit()
    finally:
        db.close()

    staging = diagnostics(client, "LOT-STATE", staging_id, 0).json()
    assert staging["reason"] == "import_not_published"
    assert staging["segments"] == []

    failed = diagnostics(client, "LOT-STATE", failed_id, 0).json()
    assert failed["reason"] == "import_failed"
    assert failed["segments"] == []

    # the committed import is still fully queryable
    assert diagnostics(client, "LOT-STATE", good["import_id"], 0).status_code == 200


def test_superseded_version_stays_queryable_after_reimport(client):
    v1 = post(client, "LOT-OLD", make_stream(DEMO)).json()
    v2_stream = make_stream(
        [
            make_batch(["Q-1"], [None], dictionary=["冷隔"], indices=[0]),
            make_batch(["Q-2"], [None], dictionary=["气孔"], indices=[0]),
        ]
    )
    v2 = post(client, "LOT-OLD", v2_stream).json()
    assert v2["version"] == v1["version"] + 1

    # the previous version is superseded; its diagnostics are still there
    old = diagnostics(client, "LOT-OLD", v1["import_id"], 0).json()
    assert old["status"] == "superseded"
    assert old["available"] is True
    assert [s["defect_name"] for s in old["segments"]] == ["气孔", "缩松", "气孔"]

    # the new version reports index 0 with its own per-segment meanings
    new = diagnostics(client, "LOT-OLD", v2["import_id"], 0).json()
    assert [s["defect_name"] for s in new["segments"]] == ["冷隔", "气孔"]
    # a 换报 also keeps the old code meanings: 冷隔 gets a fresh code, 气孔 reuses
    assert {s["defect_name"]: s["defect_code"] for s in new["segments"]}["气孔"] == 1


def test_import_of_another_lot_is_not_found(client):
    imported = post(client, "LOT-X1", make_stream(DEMO)).json()
    other = post(client, "LOT-X2", make_stream(DEMO)).json()
    resp = diagnostics(client, "LOT-X2", imported["import_id"], 0)
    assert resp.status_code == 404
    assert diagnostics(client, "LOT-X2", other["import_id"], 0).status_code == 200
    # the by-import_id-only form is the fallback when the lot is unknown
    by_id = client.get(
        f"/imports/{imported['import_id']}/index-diagnostics", params={"index": 0}
    )
    assert by_id.status_code == 200
    assert by_id.json()["lot_no"] == "LOT-X1"


def test_duplicate_dictionary_entries_are_reported_as_distinct_indices(client):
    """A dictionary may hold the same name twice; the raw indices still differ."""
    stream = make_stream(
        [
            make_batch(
                ["P-1", "P-2", "P-3"],
                [None, None, None],
                dictionary=["气孔", "气孔", "砂眼"],
                indices=[0, 1, 2],
            )
        ]
    )
    resp = post(client, "LOT-DUP", stream)
    assert resp.status_code == 200, resp.text
    import_id = resp.json()["import_id"]
    payload = diagnostics(client, "LOT-DUP", import_id, 0).json()["segments"]
    assert payload == [
        {"segment_no": 0, "defect_name": "气孔", "defect_code": 1,
         "row_count": 1, "first_row_no": 0}
    ]
    payload = diagnostics(client, "LOT-DUP", import_id, 1).json()["segments"]
    assert payload == [
        {"segment_no": 0, "defect_name": "气孔", "defect_code": 1,
         "row_count": 1, "first_row_no": 1}
    ]


def test_segment_with_only_null_indices_is_not_listed(client):
    stream = make_stream(
        [
            make_batch(
                ["P-1", "P-2", "P-3"],
                [None, None, None],
                dictionary=["气孔"],
                indices=[0, None, None],
            )
        ]
    )
    resp = post(client, "LOT-NULLROW", stream)
    import_id = resp.json()["import_id"]
    payload = diagnostics(client, "LOT-NULLROW", import_id, 0).json()
    # only the real reference counts; NULL rows are not an index reference
    assert payload["segments"] == [
        {"segment_no": 0, "defect_name": "气孔", "defect_code": 1,
         "row_count": 1, "first_row_no": 0}
    ]


def test_diagnostics_retention_failure_keeps_previous_version(client):
    """A failure while storing diagnostics must not publish this 换报."""
    v1 = post(client, "LOT-FAIL", make_stream(DEMO)).json()
    before_detail = client.get("/lots/LOT-FAIL/detail").json()
    before_codes = client.get("/lots/LOT-FAIL/codes").json()
    before_diag = diagnostics(client, "LOT-FAIL", v1["import_id"], 0).json()

    db_path = os.environ["CASTING_DB_PATH"]
    db = sqlite3.connect(db_path)
    try:
        db.execute(
            "CREATE TRIGGER fail_diag BEFORE INSERT ON import_segment_index"
            " BEGIN SELECT RAISE(ABORT, 'simulated diagnostics retention failure'); END"
        )
        db.commit()
    finally:
        db.close()

    try:
        v2 = make_stream(
            [make_batch(["Q-1"], [None], dictionary=["全新缺陷"], indices=[0])]
        )
        resp = post(client, "LOT-FAIL", v2)
        assert resp.status_code == 503, resp.text
        assert "diagnostics" in resp.json()["detail"]
    finally:
        db = sqlite3.connect(db_path)
        try:
            db.execute("DROP TRIGGER fail_diag")
            db.commit()
        finally:
            db.close()

    # old detail, codes and diagnostics keep being served
    assert client.get("/lots/LOT-FAIL/detail").json() == before_detail
    assert client.get("/lots/LOT-FAIL/codes").json() == before_codes
    assert diagnostics(client, "LOT-FAIL", v1["import_id"], 0).json() == before_diag

    # the failed 换报 did not publish a version and did not mint a code
    current = client.get("/lots/LOT-FAIL").json()
    assert current["import_id"] == v1["import_id"]
    global_names = {c["name"] for c in client.get("/codes").json()["codes"]}
    assert "全新缺陷" not in global_names
    log = client.get("/lots/LOT-FAIL/imports").json()["imports"]
    assert log[0]["status"] == "failed"
    assert "diagnostics retention failed" in log[0]["error"]

    # the lot is usable again and the retry issues the code at commit time
    retry = post(client, "LOT-FAIL", make_stream(
        [make_batch(["Q-1"], [None], dictionary=["全新缺陷"], indices=[0])]
    ))
    assert retry.status_code == 200, retry.text
    assert retry.json()["new_code_count"] == 1
    new_code = {c["name"]: c["code"] for c in client.get("/codes").json()["codes"]}[
        "全新缺陷"
    ]
    assert new_code == 5  # the four demo names already took codes 1..4
    assert diagnostics(
        client, "LOT-FAIL", retry.json()["import_id"], 0
    ).json()["segments"] == [
        {"segment_no": 0, "defect_name": "全新缺陷",
         "defect_code": new_code,
         "row_count": 1, "first_row_no": 0}
    ]


def test_old_database_is_migrated_in_place(tmp_path):
    """A database created by the previous release gets the new columns."""
    db_path = tmp_path / "old.db"
    db = sqlite3.connect(db_path)
    try:
        db.executescript(
            """
            CREATE TABLE defect_code (
                code INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                first_import_id INTEGER NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE lot (
                lot_no TEXT PRIMARY KEY, current_import_id INTEGER,
                updated_at TEXT NOT NULL);
            CREATE TABLE import_record (
                import_id INTEGER PRIMARY KEY AUTOINCREMENT,
                lot_no TEXT NOT NULL, version INTEGER NOT NULL,
                status TEXT NOT NULL,
                row_count INTEGER NOT NULL DEFAULT 0,
                null_defect_count INTEGER NOT NULL DEFAULT 0,
                distinct_name_count INTEGER NOT NULL DEFAULT 0,
                new_code_count INTEGER NOT NULL DEFAULT 0,
                error TEXT, created_at TEXT NOT NULL, finished_at TEXT,
                UNIQUE (lot_no, version));
            CREATE TABLE import_name (
                import_id INTEGER NOT NULL, local_id INTEGER NOT NULL,
                name TEXT NOT NULL, code INTEGER,
                PRIMARY KEY (import_id, local_id), UNIQUE (import_id, name));
            CREATE TABLE detail (
                import_id INTEGER NOT NULL, row_no INTEGER NOT NULL,
                segment_no INTEGER NOT NULL, segment_row INTEGER NOT NULL,
                part_no TEXT, line_no TEXT, local_name_id INTEGER,
                PRIMARY KEY (import_id, row_no));
            """
        )
        db.execute(
            "INSERT INTO import_record(lot_no, version, status, created_at)"
            " VALUES ('OLD-LOT', 1, 'committed', '2024-01-01T00:00:00Z')"
        )
        db.execute(
            "INSERT INTO lot(lot_no, current_import_id, updated_at)"
            " VALUES ('OLD-LOT', 1, '2024-01-01T00:00:00Z')"
        )
        db.commit()
    finally:
        db.close()

    # importing the app runs init_db; the legacy import now answers explicitly
    os.environ["CASTING_DB_PATH"] = str(db_path)
    os.environ["CASTING_TMP_DIR"] = str(tmp_path / "tmp")
    os.environ["CASTING_RECOVER_STALE_STAGING"] = "0"
    import sys

    for module in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        del sys.modules[module]
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        payload = diagnostics(client, "OLD-LOT", 1, 0).json()
        assert payload["reason"] == "legacy_import_without_diagnostics"
        assert payload["available"] is False
        # the lot itself is still readable
        assert client.get("/lots/OLD-LOT").json()["import_id"] == 1
