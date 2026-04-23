import yaml
from typing import Any, Dict
from estimation_evaluation_toolbox.utils.misc import merge_dicts


def save_to_yaml(fname: str, dict: Dict[str, Any]):
    with open(fname, "w") as outfile:
        yaml.dump(
            dict,
            outfile,
            default_flow_style=False,
        )


def load_from_yaml(fname: str) -> Dict[str, Any]:
    with open(fname, "r") as infile:
        return yaml.safe_load(infile)


def update_yaml(fname: str, dict_update) -> None:
    contents = load_from_yaml(fname)
    merged = merge_dicts(contents, dict_update)
    save_to_yaml(fname, merged)
    return None


def ikalibr_config_style_yaml(fname: str, config_dict: Dict[str, Any]):
    fix_empty_lists(config_dict)
    with open(fname, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2, sort_keys=False)


def fix_empty_lists(d):
    for key, value in d.items():
        if value is None and "Topics" in key:
            d[key] = []
        elif isinstance(value, dict):
            fix_empty_lists(value)
    return d
