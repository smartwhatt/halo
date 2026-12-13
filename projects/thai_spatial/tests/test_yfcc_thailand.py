"""YFCC metadata Thailand filter tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

from scripts.yfcc_thailand import filter_stream

_HEADER = (
    "photoid,uid,title,description,usertags,longitude,latitude,accuracy,pageurl,downloadurl,licensename,licenseurl,"
    "datetaken\n"
)


def test_filter_stream_writes_only_thailand_rows(tmp_path: Path) -> None:
    body = (
        _HEADER
        + '1,u1,"Bangkok market",,tags,100.5018,13.7563,16,https://flickr/1,https://cdn/1.jpg,'
        + '"Attribution License",https://creativecommons.org/licenses/by/2.0/,2008-05-01 10:00:00.0\n'
        + '2,u2,"Berlin street",,tags,13.405,52.52,16,https://flickr/2,https://cdn/2.jpg,'
        + '"Attribution License",https://creativecommons.org/licenses/by/2.0/,2008-05-01 10:00:00.0\n'
        + '3,u3,"No coords",,tags,,,,https://flickr/3,https://cdn/3.jpg,'
        + '"Attribution License",https://creativecommons.org/licenses/by/2.0/,2009-01-01 10:00:00.0\n'
    )
    output = io.StringIO()
    stats = filter_stream(io.StringIO(body), output)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [row["photo_id"] for row in rows] == ["1"]
    assert rows[0]["license_name"] == "Attribution License"
    assert stats["rows_scanned"] == 3
    assert stats["rows_in_thailand"] == 1
    assert stats["by_license"] == {"Attribution License": 1}
    assert stats["by_year"] == {"2008": 1}


def test_filter_stream_rejects_malformed_metadata(tmp_path: Path) -> None:
    try:
        filter_stream(io.StringIO("foo,bar\n1,2\n"), None)
    except ValueError as error:
        assert "missing required column" in str(error)
    else:
        raise AssertionError("a metadata CSV without coordinates must fail")
