"""Load the same Aerosonde airframe from JSON, YAML and TOML."""

from dataclasses import fields

from pyuavsim.aircraft.airframe_parameters import (
    load_airframe_parameters_from_json,
    load_airframe_parameters_from_toml,
    load_airframe_parameters_from_yaml,
)

loaders = {
    "json": load_airframe_parameters_from_json,
    "yaml": load_airframe_parameters_from_yaml,
    "toml": load_airframe_parameters_from_toml,
}
parameters = {
    extension: load(f"config/aerosonde_parameters.{extension}")
    for extension, load in loaders.items()
}

print("Aerosonde airframe parameters")
print(f"{'Parameter':<18}" + "".join(f"{ext.upper():>16}" for ext in parameters))
for field in fields(parameters["yaml"]):
    values = [getattr(params, field.name) for params in parameters.values()]
    print(f"{field.name:<18}" + "".join(f"{value:16.6g}" for value in values))
