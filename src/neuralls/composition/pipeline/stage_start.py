"""What every ``neuralls stage`` does before its kind's work, whatever the kind.

It checks that the interpreter has the runtime versions the rendered pipeline records and that
the profile's roots are the machine's, then applies the machine's thread count. It holds no
dispatch over the unit kinds, which would import every kind's runner: each kind's code dep is
this module's import closure beside its own runner's, so a change here reruns every stage and a
change to one kind's runner reruns only that kind.
"""

from __future__ import annotations

from typing import assert_never

from neuralls.composition.pipeline.layout import RUNTIME_VERSIONS_FILE
from neuralls.composition.pipeline.machine import StageMachine, enter_stage_machine
from neuralls.composition.pipeline.runtime_versions import (
    GitPin,
    InstalledPin,
    NotInstalled,
    PackagePin,
    ReleasePin,
    parse_runtime_versions_document,
    require_installed,
)
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.installed_packages import installed_commit, installed_version


def installed_pin(pin: PackagePin) -> InstalledPin:
    """What this interpreter has of ``pin``'s package: its version, or its git commit."""
    distribution = pin.package.value
    match pin.pin:
        case ReleasePin():
            version = installed_version(distribution)
            return NotInstalled() if version is None else ReleasePin(version)
        case GitPin():
            commit = installed_commit(distribution)
            return NotInstalled() if commit is None else GitPin(commit)
        case unreachable:
            assert_never(unreachable)


def start_stage(checkout: CheckoutRoot, settings: NeurallsSettings) -> StageMachine:
    """Check the runtime versions and the machine, then apply the machine's thread count.

    Raises:
        FileNotFoundError: The checkout has no rendered runtime versions file.
        InvalidRuntimeVersionsError: The runtime versions file is malformed.
        RuntimeVersionDriftError: An installed runtime package differs from its pin.
        Every error of `enter_stage_machine`.
    """
    versions_file = checkout.path.joinpath(*RUNTIME_VERSIONS_FILE.path.parts)
    require_installed(
        parse_runtime_versions_document(versions_file.read_text(encoding="utf-8")),
        installed_pin,
    )
    return enter_stage_machine(checkout, settings)
