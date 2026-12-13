"""Versioned record schemas shared by the rendered and real-image pipelines.

Each record is a dataclass with a `schema_version`, strict decoding through
`decode_record` (unknown keys, missing required keys and wrong types raise) and
an invariant `validate` call. The JSON Schema files under `schemas/v1/` are
generated from these classes by `scripts/export_schemas.py`; they are the
machine-readable contract for the teammate-owned rendered pipeline.
"""

from __future__ import annotations

import dataclasses
import types
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


class SchemaError(ValueError):
    """A record is missing a required key, carries an unknown key, or breaks an invariant."""


def encode(value: Any) -> Any:
    """Convert a record tree to JSON-safe primitives (enums to values, dataclasses to dicts)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: encode(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [encode(item) for item in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    raise SchemaError(f"cannot encode value of type {type(value).__name__}")


def _decode_value(expected: Any, value: Any, where: str) -> Any:
    origin = get_origin(expected)
    if origin is None and dataclasses.is_dataclass(expected) and isinstance(expected, type):
        return decode_record(expected, value)
    if origin is None and isinstance(expected, type) and issubclass(expected, Enum):
        try:
            return expected(value)
        except ValueError as exc:
            allowed = ", ".join(member.value for member in expected)
            raise SchemaError(f"{where}: {value!r} is not one of {{{allowed}}}") from exc
    if origin is types.UnionType or origin is Union:
        members = [member for member in get_args(expected) if member is not type(None)]
        if value is None:
            if type(None) in get_args(expected):
                return None
            raise SchemaError(f"{where}: null is not allowed")
        failures: list[str] = []
        for member in members:
            try:
                return _decode_value(member, value, where)
            except (SchemaError, TypeError) as exc:
                failures.append(str(exc))
        raise SchemaError(f"{where}: {value!r} matches no allowed type ({'; '.join(failures)})")
    if origin is Literal:
        allowed = get_args(expected)
        if value not in allowed:
            raise SchemaError(f"{where}: {value!r} is not one of {allowed}")
        return value
    if origin in (list, tuple):
        (item_type,) = get_args(expected) or (Any,)
        if not isinstance(value, list):
            raise SchemaError(f"{where}: expected a list, got {type(value).__name__}")
        return [_decode_value(item_type, item, f"{where}[{index}]") for index, item in enumerate(value)]
    if origin is dict:
        key_type, value_type = get_args(expected) or (str, Any)
        if not isinstance(value, dict):
            raise SchemaError(f"{where}: expected a mapping, got {type(value).__name__}")
        if key_type is not str:
            raise SchemaError(f"{where}: only string-keyed mappings are supported")
        return {str(key): _decode_value(value_type, item, f"{where}.{key}") for key, item in value.items()}
    if expected is Any:
        return value
    if expected is str:
        if not isinstance(value, str):
            raise SchemaError(f"{where}: expected a string, got {type(value).__name__}")
        return value
    if expected is bool:
        if not isinstance(value, bool):
            raise SchemaError(f"{where}: expected a boolean, got {type(value).__name__}")
        return value
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaError(f"{where}: expected an integer, got {type(value).__name__}")
        return value
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SchemaError(f"{where}: expected a number, got {type(value).__name__}")
        return float(value)
    raise SchemaError(f"{where}: unsupported declared type {expected!r}")


def decode_record(cls: type, data: Any) -> Any:
    """Decode one mapping into `cls`, rejecting unknown and missing required keys."""
    if not isinstance(data, dict):
        raise SchemaError(f"{cls.__name__}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    fields = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise SchemaError(f"{cls.__name__}: unknown key(s) {unknown}")
    kwargs: dict[str, Any] = {}
    for name, field in fields.items():
        if name not in data:
            if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
                raise SchemaError(f"{cls.__name__}: missing required key {name!r}")
            continue
        kwargs[name] = _decode_value(hints[name], data[name], f"{cls.__name__}.{name}")
    record = cls(**kwargs)
    record.validate()
    return record


def _schema_major(version: str) -> str:
    """Return "<name>/<major>" from a "<name>/<major>.<minor>" version string."""
    name, _, number = version.partition("/")
    return f"{name}/{number.split('.', 1)[0]}"


class Record:
    """Base class for a versioned record: JSON round-trip plus invariant validation."""

    schema_version: str

    def to_dict(self) -> dict[str, Any]:
        """Return the record as JSON-safe primitives."""
        return encode(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Any:
        """Decode a mapping into this record and run its invariants."""
        return decode_record(cls, data)

    def validate(self) -> None:
        """Override to check invariants; must raise `SchemaError` with the offending field."""

    def require_schema_version(self, expected: str) -> None:
        """Refuse a record whose schema name or major version differs from `expected`."""
        actual_major = _schema_major(self.schema_version)
        expected_major = _schema_major(expected)
        if actual_major != expected_major:
            raise SchemaError(
                f"{type(self).__name__}.schema_version is {self.schema_version!r}, expected major {expected_major!r}"
            )


def json_schema_type(expected: Any) -> dict[str, Any]:
    """Describe a field's declared type as a JSON Schema fragment (used by export_schemas)."""
    origin = get_origin(expected)
    if origin is None and dataclasses.is_dataclass(expected) and isinstance(expected, type):
        return {"$ref": f"#/$defs/{expected.__name__}"}
    if origin is None and isinstance(expected, type) and issubclass(expected, Enum):
        return {"type": "string", "enum": [member.value for member in expected]}
    if origin in (types.UnionType, Union):
        members = list(get_args(expected))
        nullable = type(None) in members
        fragments = [json_schema_type(member) for member in members if member is not type(None)]
        if nullable:
            return {"anyOf": [*fragments, {"type": "null"}]}
        return fragments[0] if len(fragments) == 1 else {"anyOf": fragments}
    if origin is Literal:
        return {"enum": list(get_args(expected))}
    if origin in (list, tuple):
        (item_type,) = get_args(expected) or (Any,)
        return {"type": "array", "items": json_schema_type(item_type)}
    if origin is dict:
        return {"type": "object", "additionalProperties": json_schema_type(get_args(expected)[1])}
    if expected is Any:
        return {}
    return {"type": {str: "string", bool: "boolean", int: "integer", float: "number"}.get(expected, "object")}


def record_json_schema(cls: type) -> dict[str, Any]:
    """Build a Draft 2020-12 JSON Schema for one record class and its nested records."""
    definitions: dict[str, Any] = {}

    def add(record_cls: type) -> None:
        if record_cls.__name__ in definitions:
            return
        hints = get_type_hints(record_cls)
        definitions[record_cls.__name__] = {"type": "object", "properties": {}, "required": []}
        properties = definitions[record_cls.__name__]["properties"]
        required = definitions[record_cls.__name__]["required"]
        for field in dataclasses.fields(record_cls):
            properties[field.name] = json_schema_type(hints[field.name])
            if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
                required.append(field.name)
            for nested in _nested_dataclasses(hints[field.name]):
                add(nested)
        definitions[record_cls.__name__]["additionalProperties"] = False

    add(cls)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://whitecircle.local/thai-spatial/schemas/{cls.__name__}.json",
        "$defs": definitions,
        "title": cls.__name__,
        **{"$ref": f"#/$defs/{cls.__name__}"},
    }


def _nested_dataclasses(expected: Any) -> list[type]:
    """Return the record classes nested anywhere inside a declared field type."""
    origin = get_origin(expected)
    if origin is None:
        if dataclasses.is_dataclass(expected) and isinstance(expected, type):
            return [expected]
        return []
    found: list[type] = []
    for argument in get_args(expected):
        found.extend(_nested_dataclasses(argument))
    return found
