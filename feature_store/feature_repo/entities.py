"""Feast ENTITY: the key features are attached to. One monitoring station = one entity."""
from feast import Entity, ValueType

station = Entity(
    name="station",
    join_keys=["station"],
    value_type=ValueType.STRING,
    description="Beijing air-quality monitoring station name (12 stations, e.g. 'Dongsi')",
    owner="student1-data-ml",
)
