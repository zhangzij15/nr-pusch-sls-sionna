"""Read unambiguous simulation records and publish related outputs together."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import tempfile


def _strict_equal(left, right):
    """Compare JSON-compatible values without conflating bool with int/float."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_strict_equal(left[k], right[k]) for k in left)
    return left == right


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key {name!r}")
        result[name] = value
    return result


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {token}")
    return value


def load_strict_json(path):
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig") as handle:
            return json.load(handle, object_pairs_hook=_unique_fields, parse_constant=_finite_float,
                             parse_float=_finite_float)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"Unable to read JSON file {path.name}: {exc}") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def check_cases(config, row):
    """Legacy manifests can omit cases. An explicit list must match each seed."""
    if "cases" not in config:
        return
    cases = config["cases"]
    if (not isinstance(cases, list) or not cases or any(c not in ("full_buffer", "ftp3") for c in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError("Invalid cases in configuration.json")
    if not isinstance(row.get("cases"), dict) or set(row["cases"]) != set(cases):
        raise ValueError(f"Seed {row.get('seed')} cases do not match configuration.json")


def check_layout(root, *, is_sweep):
    """Prevent automatic report selection from picking up an unrelated older run."""
    if is_sweep:
        if (root / "configuration.json").is_file() or (root / "seeds").is_dir():
            raise ValueError("Output already contains a single run. Use a separate directory for the CSI sweep.")
    elif any((root / f"srs_{s}_dmrs_{d}").is_dir() for s in ("ice", "rce") for d in ("ice", "rce")):
        raise ValueError("Output already contains a CSI sweep. Use a separate directory for a single run.")


@contextmanager
def staged_outputs():
    """Stage files on their target volume and undo earlier replacements on a write error."""
    folders = {}
    changes = []
    preserve = set()

    def stage(directory):
        if directory not in folders:
            directory.mkdir(parents=True, exist_ok=True)
            folders[directory] = Path(tempfile.mkdtemp(dir=directory, prefix=".sls-"))
            (folders[directory] / "new").mkdir()
        return folders[directory] / "new"

    try:
        yield stage
        for directory, temp in folders.items():
            new = temp / "new"
            for source in sorted(new.rglob("*"), key=lambda p: (p.name == "configuration.json", p)):
                if source.is_dir():
                    continue
                relative = source.relative_to(new)
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                backup = None
                if target.exists():
                    backup = temp / "old" / relative
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(target, backup)
                    except OSError:
                        shutil.copy2(target, backup)
                os.replace(source, target)
                changes.append((target, backup, temp))
    except BaseException as error:
        for target, backup, temp in reversed(changes):
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except OSError as exc:
                preserve.add(temp)
                error.add_note(f"Unable to restore {target}: {exc}. Recovery files retained in {temp}")
        raise
    finally:
        for temp in folders.values():
            if temp not in preserve:
                shutil.rmtree(temp)


@contextmanager
def simulation_outputs(directories, configs, save_json):
    """Checkpoint fresh/compatible runs directly. Isolate replacements until all modes succeed."""
    with staged_outputs() as stage:
        working = dict(directories)
        for mode, directory in directories.items():
            try:
                old = load_strict_json(directory / "configuration.json")
            except FileNotFoundError:
                continue
            except ValueError:
                old = None
            keys = ("seed_signature_prefix", "srs_csi", "dmrs_csi")
            if not isinstance(old, dict) or any(not _strict_equal(old.get(k), configs[mode][k]) for k in keys):
                working[mode] = stage(directory)
                (working[mode] / "seeds").mkdir()
        yield working
        for mode, directory in directories.items():
            # save_json already replaces one manifest atomically. Group it
            # with other files only when a replacement or sweep needs it.
            dest = stage(directory) if len(directories) > 1 or working[mode] != directory else directory
            save_json(dest / "configuration.json", configs[mode])
