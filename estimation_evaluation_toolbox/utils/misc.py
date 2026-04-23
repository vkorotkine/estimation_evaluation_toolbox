import subprocess
import sys
from pathlib import Path
from typing import Union


def run_terminal_command(
    run_dir: Union[Path, str, None],
    cmd: str,
    save_log: bool = True,
    executable: str = "/bin/bash",
    command_fname: str = "command.txt",
):
    if run_dir is not None and save_log:
        with open(run_dir / command_fname, "w") as f:
            f.write(cmd)

        with open(run_dir / "stdout.log", "wb") as f:
            process = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=str(run_dir),
                executable=executable,
            )
            for c in iter(lambda: process.stdout.read(1), b""):
                sys.stdout.buffer.write(c)
                sys.stdout.buffer.flush()
                f.write(c)
                f.flush()

    else:
        process = subprocess.Popen(
            cmd,
            shell=True,
            cwd=str(run_dir) if run_dir else None,
            executable=executable,
        )

    process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)


def merge_dicts(base, override):
    import copy

    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value
    return result
