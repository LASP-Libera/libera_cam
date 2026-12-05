import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

pytest_plugins = ["tests.plugins.aws_fixtures"]


@pytest.fixture(scope="session")
def monkeypatch_session():
    """Session-scoped monkeypatch for autouse AWS fixtures."""
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="session")
def test_data_path():
    """Returns the Path to the test_data directory"""
    return Path(sys.modules[__name__.split(".")[0]].__file__).parent / "test_data"


@pytest.fixture
def generate_input_manifest(tmp_path, test_data_path):
    """Build and write an input manifest from DITL test data.

    Returns a callable: ``generate_input_manifest(configuration={}, extra_files=())`` writes a
    manifest of the DITL files plus ``extra_files`` with the given ``configuration`` dict and
    returns its path.
    """
    from libera_utils.io.manifest import Manifest, ManifestType

    ditl_data_path = test_data_path / "DITL_3min"
    filenames = (
        ditl_data_path
        / "LIBERA_L1A_WFOV-SCI-DECODED_V5-10-6_20280212T034136_20280212T034141_R20260904T171104000000.nc",
        ditl_data_path / "LIBERA_SPICE_AZROT-CK_V5-8-4_20280212T033106_20280212T040027_R20260606T131711000000.bc",
        ditl_data_path / "LIBERA_SPICE_JPSS-CK_V5-4-2_20280212T000000_20280212T235959_R20260106T200637000000.bc",
        ditl_data_path / "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280212T000000_20280212T235959_R20260106T200633000000.bsp",
    )

    def _build(configuration: dict | None = None, extra_files: Sequence[Path] = ()):
        input_manifest = Manifest(
            manifest_type=ManifestType.INPUT,
            files=[],
            configuration=dict(configuration) if configuration is not None else {},
        )
        input_manifest.add_files(*filenames, *extra_files)
        return input_manifest.write(tmp_path)

    return _build


@pytest.fixture
def test_ditl_l1a_file_path(test_data_path):
    """Returns the Path to a sample L1A NetCDF file from the Day in the Life (DITL) test data"""
    return (
        test_data_path
        / "DITL_3min"
        / "LIBERA_L1A_WFOV-SCI-DECODED_V5-10-6_20280212T034136_20280212T034141_R20260904T171104000000.nc"
    )


@pytest.fixture
def make_extended_l1a(test_ditl_l1a_file_path):
    """Return a callable to scale or slice the DITL L1A fixture to a new NetCDF path.

    Usage: ``make_extended_l1a(output_path, copies=2)`` writes a scaled file and returns
    ``output_path``. Negative ``copies`` selects a percentage slice of the time range.
    """
    from tests.helpers.l1a_scaling import make_extended_l1a as _make_extended_l1a

    def _build(output_path: Path, copies: int = 2) -> Path:
        _make_extended_l1a(test_ditl_l1a_file_path, output_path, copies=copies)
        return output_path

    return _build


@pytest.fixture
def local_data_path():
    """Returns the Path to the calibration_data directory"""
    return Path(sys.modules[__name__.split(".")[0]].__file__).parent.parent / "libera_cam" / "ground_calibration_data"


@pytest.fixture
def make_trimmed_nom_hk(tmp_path):
    """Return a callable that writes a synthetic TRIMMED NOM-HK file.

    Usage: ``make_trimmed_nom_hk(trimmed_product, packet_times)`` writes a file on the NOM-HK L1A
    definition with ``ProductID`` ``trimmed_product``, one packet per ``PACKET_ICIE_TIME`` in
    ``packet_times`` (datetime64), and returns its path. Every other variable is filled with 1, or
    ``b"A"`` for byte strings.
    """
    from libera_utils.io.netcdf import write_libera_data_product
    from libera_utils.l1a.nom_hk_trim import get_trimmed_nom_hk_product_definition

    output_dir = tmp_path / "trimmed"
    output_dir.mkdir()

    def _build(trimmed_product, packet_times) -> Path:
        definition = get_trimmed_nom_hk_product_definition(trimmed_product)
        packet_times = np.asarray(packet_times, dtype="datetime64[ns]")
        data = {"PACKET_ICIE_TIME": packet_times}
        for name, variable in {**definition.coordinates, **definition.variables}.items():
            if name == "PACKET_ICIE_TIME":
                continue
            # NOM-HK dimensions are PACKET and fixed-length ARRAY_<n>
            shape = tuple(
                packet_times.size if dim == "PACKET" else int(dim.split("_")[1]) for dim in variable.dimensions
            )
            dtype = np.dtype(variable.dtype)
            data[name] = np.full(shape, b"A" if dtype.kind == "S" else 1, dtype=dtype)
        filename = write_libera_data_product(
            definition,
            data,
            output_dir,
            time_variable="PACKET_ICIE_TIME",
            dynamic_product_attributes={"algorithm_version": "1.0.0", "input_files": ["nom_hk.nc"]},
        )
        return Path(filename.path)

    return _build
