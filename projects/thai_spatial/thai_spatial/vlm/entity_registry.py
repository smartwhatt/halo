"""Question-local canonical IDs and validated Thai surfaces for entity answers.

`build_registry` gives each entity a question grounds a stable ID and its accepted Thai
surfaces; `canonicalize_symbolic_answer` rewrites an entity answer to those IDs plus the
surface map the reward reads, so matching runs on the entity, not exact Thai spelling.
A surface several entities accept is reported ambiguous and never guessed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..rewards.normalization import clean_surface
from ..schemas.qa import AnswerType, SymbolicAnswer
from .contracts import OperationStep, VlmOutputError, ensure_thai_surface
from .reference_grounding import normalize_entity_label

#: Entity IDs are "e1", "e2", ... in the registry's deterministic declaration order.
ENTITY_ID_PREFIX = "e"

#: Every code `validate_entity_answer` may report; stable, machine-readable names.
ENTITY_FINDING_CODES: tuple[str, ...] = (
    "unresolved",
    "ambiguous",
    "duplicate",
    "missing",
    "wrong_count",
    "ordered_missing",
    "ordered_extra",
)

_REFERENCED_ENTITIES_SOURCE = "referenced_entities"
_GROUNDED_LABELS_SOURCE = "grounded_labels"
_OPERATION_STEPS_SOURCE = "operation_steps"
_DECLARED_SOURCES = frozenset({_REFERENCED_ENTITIES_SOURCE, _GROUNDED_LABELS_SOURCE})

#: An unmatched surface joins an entity only when the qualifier it adds is this long,
#: so a bare generic noun ("ขวด", "รถ") cannot silently become an accepted alias.
_MIN_PREFIX_LENGTH = 2
_MIN_QUALIFIER_LENGTH = 2

_STEP_TARGET_SEPARATOR_RE = re.compile(r"\s*(?:,|;|:|/|\||\(|\)|→|<-|>|และก็|กับ|และ|หรือ)\s*|\s+")


class EntityRegistryError(ValueError):
    """A question's entity vocabulary is malformed, or an answer cannot be resolved."""


@dataclass(frozen=True, kw_only=True)
class EntityFinding:
    """One entity-resolution violation with a stable code and the surface it concerns."""

    code: str
    detail: str
    item: str | None = None

    def __post_init__(self) -> None:
        if self.code not in ENTITY_FINDING_CODES:
            raise ValueError(f"unknown entity finding code {self.code!r}")
        if not self.detail.strip():
            raise ValueError("an entity finding needs a detail")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form stored on a candidate record."""
        return {"code": self.code, "detail": self.detail, "item": self.item}


class EntityRegistryQuestion(Protocol):
    """The question fields a registry reads; `VlmQuestion` satisfies it."""

    grounded_labels: Sequence[str]
    referenced_entities: Sequence[Mapping[str, Any]]
    operation_steps: Sequence[OperationStep]


def _surface_key(text: str) -> str | None:
    """Return the comparison key of one Thai surface, or None when it cleans to nothing."""
    try:
        return normalize_entity_label(text)
    except (TypeError, ValueError):
        return None


def _validated_thai_surface(text: str, *, field_name: str) -> str:
    """Clean one declared surface and require it to be Thai-only; raise when it is not."""
    cleaned = clean_surface(text)
    if not cleaned:
        raise EntityRegistryError(f"{field_name} is empty")
    try:
        ensure_thai_surface(cleaned, field_name)
    except VlmOutputError as error:
        raise EntityRegistryError(str(error)) from error
    return cleaned


def _is_thai_surface(text: str) -> bool:
    """Whether a surface generated in a free-text field is Thai-only; invalid ones are dropped."""
    try:
        ensure_thai_surface(text, "surface")
    except VlmOutputError:
        return False
    return True


def _attribute_surfaces(label_th: str, attributes: Sequence[str]) -> list[str]:
    """Thai surfaces that qualify `label_th` by one attribute (label + attribute order)."""
    surfaces: list[str] = []
    label_key = _surface_key(label_th) or ""
    for attribute in attributes:
        attribute_key = _surface_key(attribute) or ""
        if not attribute_key or attribute_key in label_key:
            continue
        surfaces.extend(
            (
                f"{label_th}{attribute}",
                f"{label_th}ที่มี{attribute}",
                f"{label_th} ที่มี {attribute}",
                f"{label_th}ที่{attribute}",
            )
        )
    if len(attributes) > 1:
        combined = "".join(attributes)
        if combined not in label_th:
            surfaces.append(f"{label_th}{combined}")
    return surfaces


@dataclass(frozen=True, kw_only=True)
class RegisteredEntity:
    """One question-local entity: its stable ID, canonical label and accepted Thai surfaces.

    `surfaces` holds only the forms this entity alone accepts; a form several entities
    accept is dropped from every one of them and kept on the registry as ambiguous
    instead. `sources` names the question fields that declared the entity, and
    `in_order_chain` marks an entity an ORDER step names, which fixes ordered coverage.
    """

    entity_id: str
    label_th: str
    attributes: tuple[str, ...] = ()
    surfaces: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    in_order_chain: bool = False


@dataclass(frozen=True, kw_only=True)
class EntityRegistry:
    """One question's entities in fixed ID order, plus the Thai surfaces they share.

    `ambiguous_surfaces` maps a normalized surface key to the IDs that accept it (two or
    more). Lookups compare normalized keys only: there is no substring or similarity
    fallback, so a surface never resolves to a guessed entity.
    """

    entities: tuple[RegisteredEntity, ...]
    ambiguous_surfaces: Mapping[str, tuple[str, ...]] = field(default_factory=dict, repr=False)

    def entity_for_id(self, entity_id: str) -> RegisteredEntity:
        """Return the entity with `entity_id`; raise `EntityRegistryError` when absent."""
        for entity in self.entities:
            if entity.entity_id == entity_id:
                return entity
        known = [entity.entity_id for entity in self.entities]
        raise EntityRegistryError(f"unknown entity id {entity_id!r}; the registry holds {known}")

    def ids_for_surface(self, surface: str) -> tuple[str, ...]:
        """Return every entity ID that accepts `surface`; empty when none or unusable."""
        cleaned = clean_surface(surface)
        if not cleaned:
            return ()
        key = _surface_key(cleaned)
        if key is None:
            return ()
        ambiguous = self.ambiguous_surfaces.get(key)
        if ambiguous is not None:
            return ambiguous
        for entity in self.entities:
            if entity.entity_id == cleaned:
                return (entity.entity_id,)
            if any(_surface_key(candidate) == key for candidate in entity.surfaces):
                return (entity.entity_id,)
        return ()

    def id_for_surface(self, surface: str) -> str | None:
        """Return the single entity ID that accepts `surface`; None when unknown or ambiguous."""
        owners = self.ids_for_surface(surface)
        return owners[0] if len(owners) == 1 else None

    def surfaces_for_ids(self, entity_ids: Sequence[str]) -> dict[str, list[str]]:
        """Return each entity's accepted Thai surfaces, keyed by ID; one entry per ID."""
        return {entity_id: list(self.entity_for_id(entity_id).surfaces) for entity_id in entity_ids}

    def declared_entity_ids(self) -> tuple[str, ...]:
        """Return the IDs of entities a grounded-label or referenced-entity declaration names."""
        declared = []
        for entity in self.entities:
            if _DECLARED_SOURCES.intersection(entity.sources):
                declared.append(entity.entity_id)
        return tuple(declared)

    def resolve_expected_order_ids(self) -> tuple[str, ...]:
        """Return the entities an ORDERED answer must cover, in registry order.

        The ORDER chain's step targets name them; when that chain names fewer than two
        entities (a legacy record without steps), every declared entity is expected.
        """
        named = tuple(entity.entity_id for entity in self.entities if entity.in_order_chain)
        return named if len(named) >= 2 else self.declared_entity_ids()


@dataclass
class _EntitySeed:
    """Mutable builder state for one entity before surfaces are finalized."""

    label_th: str
    attributes: tuple[str, ...]
    sources: set[str] = field(default_factory=set)
    claimed: list[str] = field(default_factory=list)
    in_order_chain: bool = False


def _candidate_surfaces(seed: _EntitySeed) -> list[str]:
    """Label plus attribute-qualified forms an entity accepts once it is declared."""
    return [seed.label_th, *_attribute_surfaces(seed.label_th, seed.attributes)]


def _declared_label(entry: Mapping[str, Any], index: int) -> str:
    """Read and validate one referenced entity's `label_th`."""
    if not isinstance(entry, Mapping):
        raise EntityRegistryError(f"referenced_entities[{index}] must be an object")
    label = entry.get("label_th")
    if not isinstance(label, str) or not label.strip():
        raise EntityRegistryError(f"referenced_entities[{index}].label_th must be a non-empty string")
    return _validated_thai_surface(label, field_name=f"referenced_entities[{index}].label_th")


def _declared_attributes(entry: Mapping[str, Any], index: int) -> tuple[str, ...]:
    """Read and validate one referenced entity's optional `attributes` list."""
    raw = entry.get("attributes")
    if raw is None:
        return ()
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, list | tuple):
        items = list(raw)
    else:
        raise EntityRegistryError(f"referenced_entities[{index}].attributes must be a list of strings")
    attributes: list[str] = []
    for position, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            raise EntityRegistryError(
                f"referenced_entities[{index}].attributes[{position}] must be a non-empty string"
            )
        cleaned = _validated_thai_surface(item, field_name=f"referenced_entities[{index}].attributes[{position}]")
        if cleaned not in attributes:
            attributes.append(cleaned)
    return tuple(attributes)


def _attach_surface(seeds: Sequence[_EntitySeed], surface: str, source: str) -> None:
    """Record one surface as accepted by every seed in `seeds`."""
    for seed in seeds:
        seed.sources.add(source)
        if surface not in seed.claimed:
            seed.claimed.append(surface)


def _longest_prefix_owners(seeds: Sequence[_EntitySeed], key: str) -> list[_EntitySeed]:
    """Seeds whose longest candidate surface starts or ends a prefix relation with `key`.

    A declared phrase may qualify a shorter label ("ขวดซีอิ๊ว" + "ฉลากสีเขียว") or repeat
    a longer one in its short form, so both directions count. The longest matching
    candidate wins; two seeds tied at that length stay ambiguous rather than guessed.
    """
    best_length = 0
    best: list[_EntitySeed] = []
    for seed in seeds:
        for candidate in _candidate_surfaces(seed):
            candidate_key = _surface_key(candidate)
            if candidate_key is None:
                continue
            shorter, longer = sorted((key, candidate_key), key=len)
            if len(shorter) < _MIN_PREFIX_LENGTH or len(longer) - len(shorter) < _MIN_QUALIFIER_LENGTH:
                continue
            if not longer.startswith(shorter):
                continue
            if len(candidate_key) > best_length:
                best_length = len(candidate_key)
                best = [seed]
            elif len(candidate_key) == best_length and seed not in best:
                best.append(seed)
    return best


def _claim_surface(
    seeds: list[_EntitySeed],
    surface: str,
    source: str,
    *,
    create: bool,
) -> list[_EntitySeed]:
    """Attach one declared phrase to the entities it names, or create an entity for it.

    `create` is true for grounded labels (a label the referenced entities omit still
    grounds a real object) and false for step-target phrases (those may name regions or
    actions, so only a phrase that names a declared entity joins the vocabulary).
    """
    key = _surface_key(surface)
    if key is None:
        return []
    exact = [seed for seed in seeds if any(_surface_key(candidate) == key for candidate in _candidate_surfaces(seed))]
    if exact:
        _attach_surface(exact, surface, source)
        return exact
    prefixed = _longest_prefix_owners(seeds, key)
    if prefixed:
        _attach_surface(prefixed, surface, source)
        return prefixed
    if not create:
        return []
    seed = _EntitySeed(label_th=surface, attributes=(), sources={source})
    seeds.append(seed)
    return [seed]


def _step_phrases(target: str) -> list[str]:
    """Split one operation-step target into the entity phrases it lists."""
    phrases: list[str] = []
    for chunk in _STEP_TARGET_SEPARATOR_RE.split(clean_surface(target)):
        phrase = chunk.strip()
        if phrase:
            phrases.append(phrase)
    return phrases


def _order_chain_steps(steps: Sequence[OperationStep]) -> frozenset[int]:
    """Return the ORDER steps plus the steps they transitively depend on."""
    order_steps = [step for step in steps if getattr(step.primitive, "value", step.primitive) == "ORDER"]
    if not order_steps:
        return frozenset()
    by_number = {step.step: step for step in steps}
    chain: set[int] = set()
    pending = [step.step for step in order_steps]
    while pending:
        number = pending.pop()
        if number in chain:
            continue
        chain.add(number)
        pending.extend(by_number[number].depends_on if number in by_number else ())
    return frozenset(chain)


def _finalize_registry(seeds: Sequence[_EntitySeed]) -> EntityRegistry:
    """Assign IDs, drop surfaces several entities share and build the immutable registry."""
    displays_per_seed: list[list[str]] = []
    for seed in seeds:
        displays: list[str] = []
        for display in (*_candidate_surfaces(seed), *seed.claimed):
            cleaned = clean_surface(display)
            if cleaned and cleaned not in displays:
                displays.append(cleaned)
        displays_per_seed.append(displays)
    owners: dict[str, list[str]] = {}
    for index, displays in enumerate(displays_per_seed, start=1):
        entity_id = f"{ENTITY_ID_PREFIX}{index}"
        for display in displays:
            key = _surface_key(display)
            if key is None:
                continue
            owner_ids = owners.setdefault(key, [])
            if entity_id not in owner_ids:
                owner_ids.append(entity_id)
    ambiguous = {key: tuple(owner_ids) for key, owner_ids in sorted(owners.items()) if len(owner_ids) > 1}
    entities: list[RegisteredEntity] = []
    for index, (seed, displays) in enumerate(zip(seeds, displays_per_seed, strict=True), start=1):
        entity_id = f"{ENTITY_ID_PREFIX}{index}"
        surfaces: list[str] = []
        for display in displays:
            key = _surface_key(display)
            if key is None or len(owners[key]) > 1:
                continue
            if display not in surfaces:
                surfaces.append(display)
        entities.append(
            RegisteredEntity(
                entity_id=entity_id,
                label_th=seed.label_th,
                attributes=seed.attributes,
                surfaces=tuple(surfaces),
                sources=tuple(sorted(seed.sources)),
                in_order_chain=seed.in_order_chain,
            )
        )
    return EntityRegistry(entities=tuple(entities), ambiguous_surfaces=ambiguous)


def build_registry(question: EntityRegistryQuestion) -> EntityRegistry:
    """Build the question-local entity registry: referenced entities first, then grounded labels.

    Referenced entities are numbered in their declared (reasoning) order; a grounded
    label joins the entity it names, or becomes a new one when the declarations omit it.
    Operation-step targets then contribute Thai surfaces to the entities they name, and
    the ORDER chain marks the entities an ordered answer must cover. A referenced label
    or attribute that is empty or not Thai-only raises `EntityRegistryError`, because a
    malformed declaration cannot become a trustworthy alias.
    """
    seeds: list[_EntitySeed] = []
    for index, entry in enumerate(question.referenced_entities or (), start=1):
        seeds.append(
            _EntitySeed(
                label_th=_declared_label(entry, index),
                attributes=_declared_attributes(entry, index),
                sources={_REFERENCED_ENTITIES_SOURCE},
            )
        )
    for label in question.grounded_labels or ():
        surface = _validated_thai_surface(label, field_name="grounded_labels")
        _claim_surface(seeds, surface, _GROUNDED_LABELS_SOURCE, create=True)
    steps = tuple(question.operation_steps or ())
    order_chain = _order_chain_steps(steps)
    for step in steps:
        for phrase in _step_phrases(step.target):
            if not _is_thai_surface(phrase):
                continue
            named = _claim_surface(seeds, phrase, _OPERATION_STEPS_SOURCE, create=False)
            if step.step in order_chain:
                for seed in named:
                    seed.in_order_chain = True
    return _finalize_registry(seeds)


def _answer_type(value: object) -> AnswerType:
    """Return the AnswerType of a symbolic answer; raise `EntityRegistryError` outside the enum."""
    if isinstance(value, AnswerType):
        return value
    try:
        return AnswerType(str(value))
    except ValueError as error:
        raise EntityRegistryError(f"unknown answer type {value!r}") from error


def _ambiguous_error(surface: str, entity_ids: Sequence[str]) -> EntityRegistryError:
    """The rejection for a surface several entities accept: never pick one."""
    return EntityRegistryError(
        f"the surface {surface!r} names several entities {list(entity_ids)}; qualify it by attribute"
    )


def _export_surfaces(
    registry: EntityRegistry,
    entity_ids: Sequence[str],
    natural_surfaces: Sequence[Sequence[str]],
) -> dict[str, list[str]]:
    """Registry surfaces per ID plus the answer's own Thai forms, so the answer re-parses."""
    exported = registry.surfaces_for_ids(entity_ids)
    for entity_id, surfaces in zip(entity_ids, natural_surfaces, strict=True):
        for surface in surfaces:
            if surface and surface not in exported[entity_id]:
                exported[entity_id].append(surface)
    return exported


def _resolve_label_surfaces(
    registry: EntityRegistry, answer: SymbolicAnswer
) -> tuple[list[tuple[str, str]], list[tuple[str, tuple[str, ...]]], list[str]]:
    """Resolve a LABEL answer's two surfaces into uniquely resolved, ambiguous and unknown ones.

    A symbolic value may be the bare shared noun while `label_th` is the specific form, so
    an ambiguous candidate is not an answer by itself; it is only consistent when the
    resolved entity is one of its owners.
    """
    resolved: list[tuple[str, str]] = []
    ambiguous: list[tuple[str, tuple[str, ...]]] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    for candidate in (answer.label_th, answer.value):
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        surface = clean_surface(candidate)
        if surface in seen:
            continue
        seen.add(surface)
        owners = registry.ids_for_surface(candidate)
        if len(owners) > 1:
            ambiguous.append((surface, owners))
        elif owners:
            resolved.append((surface, owners[0]))
        else:
            unresolved.append(surface)
    return resolved, ambiguous, unresolved


def _canonicalize_label(
    registry: EntityRegistry, answer: SymbolicAnswer
) -> tuple[SymbolicAnswer, dict[str, list[str]]]:
    """Rewrite a LABEL answer to its entity ID and return the surfaces the reward accepts."""
    resolved, ambiguous, _ = _resolve_label_surfaces(registry, answer)
    entity_ids = list(dict.fromkeys(entity_id for _, entity_id in resolved))
    if len(entity_ids) > 1:
        named = ", ".join(f"{surface!r}->{entity_id}" for surface, entity_id in resolved)
        raise EntityRegistryError(f"the label answer names several entities ({named}); it can only name one")
    if not entity_ids:
        if ambiguous:
            raise _ambiguous_error(ambiguous[0][0], ambiguous[0][1])
        return answer, {}
    entity_id = entity_ids[0]
    for surface, owners in ambiguous:
        if entity_id not in owners:
            raise _ambiguous_error(surface, owners)
    natural_surfaces = [surface for surface, owner in resolved if owner == entity_id]
    canonical = SymbolicAnswer(
        type=AnswerType.LABEL,
        value=entity_id,
        label_th=natural_surfaces[0],
        schema_version=answer.schema_version,
    )
    return canonical, _export_surfaces(registry, [entity_id], [natural_surfaces])


def _canonicalize_items(
    registry: EntityRegistry, answer: SymbolicAnswer, answer_type: AnswerType
) -> tuple[SymbolicAnswer, dict[str, list[str]]]:
    """Rewrite a SET/ORDERED answer to entity IDs and return the surfaces the reward accepts."""
    items = answer.value
    if not isinstance(items, list) or not items:
        raise EntityRegistryError(f"a {answer_type.value} answer must list the entity surfaces it answers")
    entity_ids: list[str] = []
    natural_surfaces: list[list[str]] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise EntityRegistryError(f"{answer_type.value} answer items must be non-empty strings, got {item!r}")
        owners = registry.ids_for_surface(item)
        if len(owners) > 1:
            raise _ambiguous_error(clean_surface(item), owners)
        if not owners:
            raise EntityRegistryError(f"the {answer_type.value} item {item!r} names no registered entity")
        entity_ids.append(owners[0])
        natural_surfaces.append([clean_surface(item)])
    repeated = [entity_id for entity_id in dict.fromkeys(entity_ids) if entity_ids.count(entity_id) > 1]
    if repeated:
        raise EntityRegistryError(f"the {answer_type.value} answer names entity {repeated[0]!r} more than once")
    canonical = SymbolicAnswer(type=answer_type, value=entity_ids, schema_version=answer.schema_version)
    return canonical, _export_surfaces(registry, entity_ids, natural_surfaces)


def canonicalize_symbolic_answer(
    question: EntityRegistryQuestion,
    *,
    registry: EntityRegistry | None = None,
) -> tuple[SymbolicAnswer, dict[str, list[str]]]:
    """Return the answer rewritten to entity IDs and the ID -> Thai surface map for the reward.

    Only LABEL, SET and ORDERED answers carry entities; every other answer type is
    returned unchanged with an empty surface map. A LABEL that names no registered entity
    at all (a near/far comparison surface) is not an entity choice and is returned
    unchanged too. Ambiguous or unresolved entity answers raise `EntityRegistryError`
    instead of guessing; the natural Thai label and the record's `answer_th` are kept.
    """
    answer = question.answer_symbolic
    answer_type = _answer_type(answer.type)
    if answer_type not in (AnswerType.LABEL, AnswerType.SET, AnswerType.ORDERED):
        return answer, {}
    registry = build_registry(question) if registry is None else registry
    if answer_type is AnswerType.LABEL:
        return _canonicalize_label(registry, answer)
    return _canonicalize_items(registry, answer, answer_type)


def _validate_label(registry: EntityRegistry, answer: SymbolicAnswer) -> list[EntityFinding]:
    """Report a LABEL answer's ambiguous, unresolved or missing entity surface."""
    resolved, ambiguous, unresolved = _resolve_label_surfaces(registry, answer)
    if not resolved and not ambiguous and not unresolved:
        return [EntityFinding(code="missing", detail="the label answer carries no Thai surface to resolve")]
    findings: list[EntityFinding] = []
    entity_ids = list(dict.fromkeys(entity_id for _, entity_id in resolved))
    if len(entity_ids) > 1:
        named = ", ".join(f"{surface!r}->{entity_id}" for surface, entity_id in resolved)
        findings.append(EntityFinding(code="ambiguous", detail=f"the label answer names several entities ({named})"))
    elif entity_ids:
        entity_id = entity_ids[0]
        for surface, owners in ambiguous:
            if entity_id not in owners:
                findings.append(
                    EntityFinding(
                        code="ambiguous",
                        detail=f"the surface {surface!r} names several entities {list(owners)}",
                        item=surface,
                    )
                )
    else:
        for surface, owners in ambiguous:
            findings.append(
                EntityFinding(
                    code="ambiguous",
                    detail=f"the surface {surface!r} names several entities {list(owners)}",
                    item=surface,
                )
            )
        if not ambiguous:
            findings.append(
                EntityFinding(
                    code="unresolved",
                    detail=f"no label surface names a registered entity: {unresolved}",
                    item=unresolved[0],
                )
            )
    return findings


def _describe_ids(registry: EntityRegistry, entity_ids: Sequence[str]) -> str:
    """Render entity IDs with their Thai labels for a finding detail."""
    return ", ".join(f"{entity_id} ({registry.entity_for_id(entity_id).label_th})" for entity_id in entity_ids)


def _validate_items(registry: EntityRegistry, answer: SymbolicAnswer, answer_type: AnswerType) -> list[EntityFinding]:
    """Report a SET/ORDERED answer's unresolved, ambiguous, duplicate and coverage problems."""
    items = answer.value
    if not isinstance(items, list) or not items:
        return [EntityFinding(code="missing", detail=f"the {answer_type.value} answer lists no entity surfaces")]
    findings: list[EntityFinding] = []
    resolved: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            findings.append(
                EntityFinding(
                    code="missing",
                    detail=f"the {answer_type.value} answer holds an empty item {item!r}",
                    item=str(item),
                )
            )
            continue
        surface = clean_surface(item)
        owners = registry.ids_for_surface(item)
        if len(owners) > 1:
            findings.append(
                EntityFinding(
                    code="ambiguous",
                    detail=f"the surface {surface!r} names several entities {list(owners)}",
                    item=surface,
                )
            )
        elif not owners:
            findings.append(
                EntityFinding(
                    code="unresolved",
                    detail=f"the surface {surface!r} names no registered entity",
                    item=surface,
                )
            )
        else:
            resolved.append(owners[0])
    distinct = list(dict.fromkeys(resolved))
    repeated = [entity_id for entity_id in distinct if resolved.count(entity_id) > 1]
    if repeated:
        findings.append(
            EntityFinding(
                code="duplicate",
                detail=f"the {answer_type.value} answer names entity {repeated[0]!r} more than once",
                item=repeated[0],
            )
        )
    wrong_count: list[str] = []
    if repeated:
        wrong_count.append(f"declared {len(items)} item(s) collapse to {len(distinct)} entities")
    if answer_type is AnswerType.ORDERED:
        expected = registry.resolve_expected_order_ids()
        if len(expected) >= 2:
            missing = [entity_id for entity_id in expected if entity_id not in distinct]
            extra = [entity_id for entity_id in distinct if entity_id not in expected]
            if missing:
                findings.append(
                    EntityFinding(
                        code="ordered_missing",
                        detail="the ordered answer omits " + _describe_ids(registry, missing),
                        item=missing[0],
                    )
                )
            if extra:
                findings.append(
                    EntityFinding(
                        code="ordered_extra",
                        detail="the ordered answer names " + _describe_ids(registry, extra),
                        item=extra[0],
                    )
                )
            if len(distinct) != len(expected):
                wrong_count.append(f"covers {len(distinct)} but the ORDER chain names {len(expected)}")
    if wrong_count:
        findings.append(
            EntityFinding(
                code="wrong_count",
                detail=f"the {answer_type.value} answer " + "; ".join(wrong_count),
            )
        )
    return findings


def validate_entity_answer(
    question: EntityRegistryQuestion,
    *,
    registry: EntityRegistry | None = None,
) -> list[EntityFinding]:
    """Return entity-resolution findings for a LABEL, SET or ORDERED answer.

    A label answer must resolve to exactly one entity (first phase: ambiguous surfaces
    and an answer naming none are reported); a list answer must resolve every item,
    name no entity twice and, when ordered, cover the entities its ORDER chain names.
    Other answer types have no entity vocabulary and report nothing. Empty findings
    mean the answer is canonicalizable; `canonicalize_symbolic_answer` raises on the
    same rejection conditions.
    """
    answer = question.answer_symbolic
    answer_type = _answer_type(answer.type)
    if answer_type not in (AnswerType.LABEL, AnswerType.SET, AnswerType.ORDERED):
        return []
    registry = build_registry(question) if registry is None else registry
    if answer_type is AnswerType.LABEL:
        return _validate_label(registry, answer)
    return _validate_items(registry, answer, answer_type)
