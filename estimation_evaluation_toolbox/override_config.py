#!/usr/bin/env python3
from typing import Any, Dict, List, Tuple


class OverrideConfig:
    """An override object for a yaml config file, particularly the iKalibr ones.
    Each element of self.overrides is a tuple,
    such that
    self.overrides[idx][0]: List specifying yaml element path. Example: ["Configor", "Prior", "LiDAROdometerType"]
    self.overrides[idx][1]: Name of the parameter. Used for storing it in dataframe.
    self.overrides[idx][2]: Value of the parameter.
    """

    def __init__(self, overrides: List[Tuple[List[str], str, Any]] = None):
        self.overrides = overrides if overrides is not None else []

    def add(self, key_path: List[str], param_name: str, value: Any):
        self.overrides.append((key_path, param_name, value))

    def build(self) -> Dict:
        result = {}
        for key_path, _, value in self.overrides:
            current = result
            for key in key_path[:-1]:
                current = current.setdefault(key, {})
            current[key_path[-1]] = value
        return result

    def get_params(self) -> Dict[str, Any]:
        return {name: value for _, name, value in self.overrides}

    def construct_override_id(self):
        parts = []
        for name, value in self.get_params().items():
            if isinstance(value, float):
                if abs(value) < 0.01 and value != 0:
                    formatted_value = f"{value:.2e}"  # Scientific notation
                else:
                    formatted_value = f"{value:.2f}"  # Regular 2 decimal places
            else:
                formatted_value = str(value)
            name = name.replace(" ", "_")
            parts.append(f"{name}_{formatted_value}")
        return "_".join(parts)
