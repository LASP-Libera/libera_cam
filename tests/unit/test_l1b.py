import argparse
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from libera_utils.constants import DataProductIdentifier
from libera_utils.io.manifest import Manifest
from libera_utils.io.product_definition import LiberaDataProductDefinition
from libera_utils.l1a.nom_hk_trim import get_trimmed_nom_hk_product_definition
from libera_utils.obsids import get_trimmed_obsid_spec

from libera_cam import l1b
from libera_cam.config import product_config_path
from libera_cam.image_parsing.read_l1a_cam_data import read_l1a_cam_data
from libera_cam.version import version as libera_cam_version

WFOV_L1A_FILENAME = "LIBERA_L1A_WFOV-SCI-DECODED_V5-4-2_20280215T135304_20280215T142141_R20260121T133743000000.nc"


class TestL1b(unittest.TestCase):
    @patch("libera_cam.l1b.Manifest")
    @patch("libera_cam.l1b.read_all_input_data")
    @patch("libera_cam.l1b.process_l1a_to_l1b")
    @patch("libera_cam.l1b.package_l1b_product")
    @patch("libera_cam.l1b.write_data_product")
    def test_algorithm(self, mock_write, mock_package, mock_process, mock_read, mock_manifest_cls):
        """
        Test the main algorithm orchestration function.
        Verifies:
        1. Input manifest is read.
        2. Data is read (Step 2).
        3. Processing is called (Step 3).
        4. Output is written (Step 4).
        5. Output manifest is created and written (Step 5-8).
        """
        # Setup Mocks
        mock_manifest = MagicMock(spec=Manifest)
        mock_manifest.files = []
        mock_manifest.configuration = {}
        mock_manifest_cls.from_file.return_value = mock_manifest

        # Setup the output manifest mock chain
        mock_out_man = MagicMock(spec=Manifest)
        mock_out_man.configuration = MagicMock()
        mock_manifest_cls.output_manifest_from_input_manifest.return_value = mock_out_man

        # Mock return values for steps
        mock_l1a_data = {"test": "data"}
        mock_dynamic_kernel_sources = ["/tmp/spice/orbit.bc"]
        mock_read.return_value = (mock_l1a_data, mock_dynamic_kernel_sources)

        mock_processed_ds = MagicMock(spec=xr.Dataset)
        mock_process.return_value = mock_processed_ds

        # Correctly mock LiberaDataProductFilename objects which have a .path attribute
        mock_output_data_filename = MagicMock()
        mock_output_data_filename.path = Path("output.nc")
        mock_output_ummg_filename = MagicMock()
        mock_output_ummg_filename.path = Path("output.json")

        # write_data_product returns a tuple of filenames
        mock_write.return_value = (mock_output_data_filename, mock_output_ummg_filename)

        # Call the algorithm
        args = argparse.Namespace(manifest="input.json")
        with patch.dict("os.environ", {"PROCESSING_PATH": "/tmp/dropbox"}):
            _ = l1b.algorithm(args)

        # Verification
        mock_manifest_cls.from_file.assert_called_with("input.json")
        mock_read.assert_called_with(mock_manifest)
        mock_process.assert_called_with(
            mock_l1a_data, mock_dynamic_kernel_sources, use_geo=True, jpss_only_mode=False, event_window=None
        )
        mock_package.assert_called_once_with(mock_processed_ds)
        mock_write.assert_called_with(
            mock_package.return_value,
            "/tmp/dropbox",
            compress_on_workers=False,
            product_definition=LiberaDataProductDefinition.from_yaml(product_config_path),
        )

        # Verify input configuration is propagated to the output manifest
        mock_out_man.configuration.update.assert_called_once_with({})

        # Verify manifest file addition (both files)
        assert mock_out_man.add_files.call_count == 2
        mock_out_man.add_files.assert_any_call(Path("output.nc"))
        mock_out_man.add_files.assert_any_call(Path("output.json"))

        mock_out_man.write.assert_called_with("/tmp/dropbox")

    @patch("libera_cam.l1b.Manifest")
    @patch("libera_cam.l1b.xr.open_dataset")
    @patch("libera_cam.l1b.LiberaDataProductFilename")
    def test_read_all_input_data(self, mock_filename_cls, mock_open_ds, mock_manifest_cls):
        """Test manifest file reading and dataset loading."""
        mock_file_info = "test_l1a.nc"
        az_file = "LIBERA_SPICE_AZROT-CK_V5-5-1_20280215T135304_20280215T142141_R20260121T234221000000.bc"
        jpss_spk = "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T220000_R20260106T200656000000.bsp"
        jpss_ck = "LIBERA_SPICE_JPSS-CK_V5-4-2_20280215T000000_20280215T220000_R20260106T200700000000.bc"
        mock_manifest = MagicMock()
        mock_manifest.files = [mock_file_info, az_file, jpss_spk, jpss_ck]
        mock_manifest.configuration = {}

        mock_ds = MagicMock(spec=xr.Dataset)
        mock_ds.variables = ["var1"]
        mock_open_ds.return_value = mock_ds

        def _filename_from_path(path):
            mock_filename = MagicMock()
            if path.endswith(".nc"):
                mock_filename.data_product_id = DataProductIdentifier.l1a_icie_wfov_sci_decoded
            elif "AZROT-CK" in path:
                mock_filename.data_product_id = DataProductIdentifier.spice_az_ck
            elif "JPSS-SPK" in path:
                mock_filename.data_product_id = DataProductIdentifier.spice_jpss_spk
            elif "JPSS-CK" in path:
                mock_filename.data_product_id = DataProductIdentifier.spice_jpss_ck
            return mock_filename

        mock_filename_cls.from_file_path.side_effect = _filename_from_path

        all_data, dynamic_kernel_sources = l1b.read_all_input_data(mock_manifest)

        assert "test_l1a.nc" in all_data
        assert all_data["test_l1a.nc"] == mock_ds
        assert dynamic_kernel_sources == [az_file, jpss_spk, jpss_ck]
        mock_open_ds.assert_called_once()

    @patch("libera_cam.l1b.xr.open_dataset")
    @patch("libera_cam.l1b.LiberaDataProductFilename")
    def test_read_all_input_data_use_geo_false_skips_spice(self, mock_filename_cls, mock_open_ds):
        """use_geo false should skip SPICE files and return an empty kernel list."""
        nc_file = "test_l1a.nc"
        spice_file = "orbit.bc"

        mock_manifest = MagicMock()
        mock_manifest.files = [nc_file, spice_file]
        mock_manifest.configuration = {"use_geo": False}

        mock_ds = MagicMock(spec=xr.Dataset)
        mock_ds.variables = ["var1"]
        mock_open_ds.return_value = mock_ds

        mock_filename = MagicMock()
        mock_filename.data_product_id = DataProductIdentifier.l1a_icie_wfov_sci_decoded
        mock_filename_cls.from_file_path.return_value = mock_filename

        with self.assertLogs("libera_cam.l1b", level="WARNING") as log_context:
            all_data, dynamic_kernel_sources = l1b.read_all_input_data(mock_manifest)

        assert dynamic_kernel_sources == []
        assert "test_l1a.nc" in all_data
        assert any("use_geo is false: skipping SPICE kernel" in msg for msg in log_context.output)

    @patch("libera_cam.l1b.read_l1a_cam_data")
    @patch("libera_cam.l1b.convert_dn_to_radiance")
    @patch("libera_cam.l1b.add_frame_geometry_to_dataset")
    @patch("libera_cam.l1b.add_geolocation_to_dataset")
    def test_process_l1a_to_l1b_spice_mode(self, mock_geo, mock_frame_geo, mock_convert, mock_read_l1a):
        """Production mode: the per-frame geometry, then geolocation, under one GeolocationKernelConfig."""
        mock_l1a_input = MagicMock(spec=xr.Dataset)
        all_input = {WFOV_L1A_FILENAME: mock_l1a_input}

        mock_lazy_ds = MagicMock(spec=xr.Dataset)
        mock_lazy_ds.image_data = MagicMock()
        mock_lazy_ds.integration_mask = MagicMock()
        mock_lazy_ds.valid_pixel_mask = MagicMock()
        mock_lazy_ds.chunk.return_value = mock_lazy_ds
        mock_lazy_ds.attrs = {}
        mock_read_l1a.return_value = mock_lazy_ds

        mock_radiance = MagicMock()
        mock_convert.return_value = mock_radiance

        mock_geo.return_value = mock_lazy_ds
        mock_frame_geo.return_value = mock_lazy_ds
        calls = Mock()
        calls.attach_mock(mock_frame_geo, "frame_geo")
        calls.attach_mock(mock_geo, "geo")

        dynamic_kernel_sources = ["/tmp/spice/orbit.bc"]
        l1b.process_l1a_to_l1b(all_input, dynamic_kernel_sources, use_geo=True)

        mock_geo.assert_called_once()
        geo_config = mock_geo.call_args.args[1]
        # The kept-pixel mask travels in the dataset as valid_pixel_mask, not as an argument.
        assert mock_geo.call_args.kwargs == {}
        # Radiance is NaN wherever the onboard pixel mask removed the pixel.
        mock_radiance.where.assert_called_once_with(mock_lazy_ds.valid_pixel_mask)
        assert mock_geo.call_args.args[0] is mock_lazy_ds
        assert geo_config.dynamic_kernel_sources == dynamic_kernel_sources

        # The spacecraft-level fields and the CK azimuth share the geolocation kernel config, and run
        # first: their kernel load caches the kernels the geolocation workers read.
        mock_frame_geo.assert_called_once_with(mock_lazy_ds, geo_config)
        assert [call[0] for call in calls.mock_calls] == ["frame_geo", "geo"]
        assert geo_config.jpss_only is False
        assert mock_lazy_ds.attrs["Geolocation_Mode"] == "production"

    @patch("libera_cam.l1b.read_l1a_cam_data")
    @patch("libera_cam.l1b.convert_dn_to_radiance")
    @patch("libera_cam.l1b.add_frame_geometry_to_dataset")
    @patch("libera_cam.l1b.add_geolocation_to_dataset")
    def test_process_l1a_to_l1b_jpss_only_mode(self, mock_jpss_geo, mock_frame_geo, mock_convert, mock_read_l1a):
        """jpss_only passes one jpss_only config to the per-frame geometry and the geolocation (LIBERA_BASE)."""
        mock_l1a_input = MagicMock(spec=xr.Dataset)
        all_input = {WFOV_L1A_FILENAME: mock_l1a_input}

        mock_lazy_ds = MagicMock(spec=xr.Dataset)
        mock_lazy_ds.image_data = MagicMock()
        mock_lazy_ds.integration_mask = MagicMock()
        mock_lazy_ds.valid_pixel_mask = MagicMock()
        mock_lazy_ds.chunk.return_value = mock_lazy_ds
        mock_lazy_ds.attrs = {}
        mock_read_l1a.return_value = mock_lazy_ds

        mock_convert.return_value = MagicMock()
        mock_jpss_geo.return_value = mock_lazy_ds
        mock_frame_geo.return_value = mock_lazy_ds

        dynamic_kernel_sources = [
            "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T220000_R20260106T200656000000.bsp",
            "LIBERA_SPICE_JPSS-CK_V5-4-2_20280215T000000_20280215T220000_R20260106T200700000000.bc",
        ]
        result = l1b.process_l1a_to_l1b(all_input, dynamic_kernel_sources, jpss_only_mode=True)

        mock_jpss_geo.assert_called_once()
        assert mock_jpss_geo.call_args.kwargs == {}
        assert mock_jpss_geo.call_args.args[0] is mock_lazy_ds
        assert mock_jpss_geo.call_args.args[1].dynamic_kernel_sources == dynamic_kernel_sources
        # The jpss_only config selects the zero azimuth in place of the azimuth CK and the LIBERA_BASE body.
        mock_frame_geo.assert_called_once()
        frame_config = mock_frame_geo.call_args.args[1]
        assert mock_jpss_geo.call_args.args[1] is frame_config
        assert frame_config.jpss_only is True
        assert frame_config.dynamic_kernel_sources == dynamic_kernel_sources
        assert mock_lazy_ds.attrs["Geolocation_Mode"] == "jpss_only"
        assert result is mock_lazy_ds

    @patch("libera_cam.l1b.read_l1a_cam_data")
    @patch("libera_cam.l1b.convert_dn_to_radiance")
    @patch("libera_cam.l1b.add_placeholder_frame_geometry_to_dataset")
    @patch("libera_cam.l1b.add_placeholder_geolocation_to_dataset")
    def test_process_l1a_to_l1b_use_geo_false(
        self, mock_placeholder, mock_placeholder_frame, mock_convert, mock_read_l1a
    ):
        """use_geo false: the placeholder paths are called; SPICE path is not."""
        mock_l1a_input = MagicMock(spec=xr.Dataset)
        all_input = {WFOV_L1A_FILENAME: mock_l1a_input}

        mock_lazy_ds = MagicMock(spec=xr.Dataset)
        mock_lazy_ds.image_data = MagicMock()
        mock_lazy_ds.integration_mask = MagicMock()
        mock_lazy_ds.valid_pixel_mask = MagicMock()
        mock_lazy_ds.sizes = {"camera_time": 2}
        mock_lazy_ds.chunk.return_value = mock_lazy_ds
        mock_lazy_ds.attrs = {}
        mock_read_l1a.return_value = mock_lazy_ds

        mock_radiance = MagicMock()
        mock_convert.return_value = mock_radiance
        mock_placeholder.return_value = mock_lazy_ds
        mock_placeholder_frame.return_value = mock_lazy_ds

        result = l1b.process_l1a_to_l1b(all_input, dynamic_kernel_sources=[], use_geo=False)

        mock_placeholder.assert_called_once_with(mock_lazy_ds)
        mock_placeholder_frame.assert_called_once_with(mock_lazy_ds)
        assert mock_lazy_ds.attrs["Geolocation_Mode"] == "use_geo_false"
        assert result is mock_lazy_ds

    @patch("libera_cam.l1b.read_l1a_cam_data")
    @patch("libera_cam.l1b.convert_dn_to_radiance")
    def test_process_l1a_to_l1b_requires_kernel_sources_when_use_geo_true(self, mock_convert, mock_read_l1a):
        """use_geo true requires non-empty SPICE kernel sources."""
        mock_l1a_input = MagicMock(spec=xr.Dataset)
        all_input = {WFOV_L1A_FILENAME: mock_l1a_input}

        mock_lazy_ds = MagicMock(spec=xr.Dataset)
        mock_lazy_ds.image_data = MagicMock()
        mock_lazy_ds.integration_mask = MagicMock()
        mock_lazy_ds.valid_pixel_mask = MagicMock()
        mock_lazy_ds.chunk.return_value = mock_lazy_ds
        mock_read_l1a.return_value = mock_lazy_ds
        mock_convert.return_value = MagicMock()

        with pytest.raises(ValueError, match="SPICE kernel sources are required for geolocation when use_geo is True"):
            l1b.process_l1a_to_l1b(all_input, dynamic_kernel_sources=[], use_geo=True)

    @patch("libera_cam.l1b.write_libera_data_product")
    def test_write_data_product(self, mock_write_libera):
        """Test data product writing wrapper."""
        mock_ds = MagicMock(spec=xr.Dataset)
        mock_ds.attrs = {}

        mock_filenames = (MagicMock(), MagicMock())
        mock_write_libera.return_value = mock_filenames

        definition = MagicMock(spec=LiberaDataProductDefinition)
        result = l1b.write_data_product(mock_ds, "/tmp/out", compress_on_workers=False, product_definition=definition)

        assert result == mock_filenames
        assert mock_ds.attrs["algorithm_version"] == libera_cam_version()
        mock_write_libera.assert_called_once()
        assert mock_write_libera.call_args.kwargs["data_product_definition"] is definition
        assert mock_write_libera.call_args.kwargs["worker_compressed_variables"] == ()

    @patch("libera_cam.l1b.write_libera_data_product")
    def test_write_data_product_names_the_dask_backed_three_dimensional_variables(self, mock_write_libera):
        """compress_on_workers passes every Dask-backed 3-D data variable, and nothing else, to libera-utils"""
        dims = ("CAMERA_TIME", "CAMERA_PIXEL_COUNT_X", "CAMERA_PIXEL_COUNT_Y")
        dataset = xr.Dataset(
            {
                "Radiance": (dims, da.zeros((2, 4, 4), chunks=1, dtype=np.float32)),
                "Latitude": (dims, da.zeros((2, 4, 4), chunks=1, dtype=np.float32)),
                "Eager_Image": (dims, np.zeros((2, 4, 4), dtype=np.float32)),
                "Quality_Flag": (("CAMERA_TIME",), da.zeros(2, chunks=1, dtype=np.uint32)),
            }
        )

        l1b.write_data_product(
            dataset,
            "/tmp/out",
            compress_on_workers=True,
            product_definition=MagicMock(spec=LiberaDataProductDefinition),
        )

        assert mock_write_libera.call_args.kwargs["worker_compressed_variables"] == ("Radiance", "Latitude")

    @patch("libera_cam.l1b.write_libera_data_product")
    def test_write_data_product_with_no_dask_backed_three_dimensional_variable_raises(self, mock_write_libera):
        """compress_on_workers with nothing to compress fails rather than quietly writing on one thread"""
        dims = ("CAMERA_TIME", "CAMERA_PIXEL_COUNT_X", "CAMERA_PIXEL_COUNT_Y")
        dataset = xr.Dataset({"Radiance": (dims, np.zeros((2, 4, 4), dtype=np.float32))})

        with pytest.raises(ValueError, match="no Dask-backed three-dimensional variable"):
            l1b.write_data_product(
                dataset,
                "/tmp/out",
                compress_on_workers=True,
                product_definition=MagicMock(spec=LiberaDataProductDefinition),
            )
        mock_write_libera.assert_not_called()


class TestReadAllInputDataSpiceKernels:
    @patch("libera_cam.l1b.xr.open_dataset")
    def test_read_all_input_data_jpss_only_mode_filters_kernels(self, mock_open_ds, caplog):
        """jpss_only collects only JPSS kernels and warns on motor kernels."""
        import logging

        nc_file = "LIBERA_L1A_WFOV-SCI-DECODED_V5-4-2_20280215T135304_20280215T142141_R20260121T133743000000.nc"
        az_file = "LIBERA_SPICE_AZROT-CK_V5-5-1_20280215T135304_20280215T142141_R20260121T234221000000.bc"
        jpss_spk = "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T220000_R20260106T200656000000.bsp"
        jpss_ck = "LIBERA_SPICE_JPSS-CK_V5-4-2_20280215T000000_20280215T220000_R20260106T200700000000.bc"

        mock_manifest = MagicMock()
        mock_manifest.files = [nc_file, az_file, jpss_spk, jpss_ck]
        mock_manifest.configuration = {"jpss_only": True}

        mock_ds = MagicMock(spec=xr.Dataset)
        mock_ds.variables = ["var1"]
        mock_open_ds.return_value = mock_ds

        with caplog.at_level(logging.WARNING):
            _, dynamic_kernel_sources = l1b.read_all_input_data(mock_manifest)

        assert dynamic_kernel_sources == [jpss_spk, jpss_ck]
        assert "jpss_only mode: skipping SPICE file" in caplog.text

    @patch("libera_cam.l1b.xr.open_dataset")
    def test_read_all_input_data_production_collects_required_kernels(self, mock_open_ds):
        """Production mode collects AZROT + JPSS kernels in furnish order."""
        nc_file = "LIBERA_L1A_WFOV-SCI-DECODED_V5-4-2_20280215T135304_20280215T142141_R20260121T133743000000.nc"
        az_file = "LIBERA_SPICE_AZROT-CK_V5-5-1_20280215T135304_20280215T142141_R20260121T234221000000.bc"
        jpss_spk = "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T220000_R20260106T200656000000.bsp"
        jpss_ck = "LIBERA_SPICE_JPSS-CK_V5-4-2_20280215T000000_20280215T220000_R20260106T200700000000.bc"

        mock_manifest = MagicMock()
        mock_manifest.files = [nc_file, jpss_ck, az_file, jpss_spk]
        mock_manifest.configuration = {}

        mock_open_ds.return_value = MagicMock(spec=xr.Dataset, variables=["var1"])

        _, dynamic_kernel_sources = l1b.read_all_input_data(mock_manifest)

        assert dynamic_kernel_sources == [az_file, jpss_spk, jpss_ck]

    @patch("libera_cam.l1b.xr.open_dataset")
    def test_read_all_input_data_duplicate_spice_raises(self, mock_open_ds):
        """Duplicate SPICE data product IDs in the manifest raise ValueError."""
        nc_file = "LIBERA_L1A_WFOV-SCI-DECODED_V5-4-2_20280215T135304_20280215T142141_R20260121T133743000000.nc"
        jpss_spk_a = "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T220000_R20260106T200656000000.bsp"
        jpss_spk_b = "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T235900_R20260106T200657000000.bsp"

        mock_manifest = MagicMock()
        mock_manifest.files = [nc_file, jpss_spk_a, jpss_spk_b]
        mock_manifest.configuration = {"jpss_only": True}

        mock_open_ds.return_value = MagicMock(spec=xr.Dataset, variables=["var1"])

        with pytest.raises(ValueError, match="Duplicate SPICE data product"):
            l1b.read_all_input_data(mock_manifest)

    @patch("libera_cam.l1b.xr.open_dataset")
    def test_read_all_input_data_missing_required_spice_raises(self, mock_open_ds):
        """Missing required SPICE kernels raise ValueError."""
        nc_file = "LIBERA_L1A_WFOV-SCI-DECODED_V5-4-2_20280215T135304_20280215T142141_R20260121T133743000000.nc"
        jpss_spk = "LIBERA_SPICE_JPSS-SPK_V5-4-2_20280215T000000_20280215T220000_R20260106T200656000000.bsp"

        mock_manifest = MagicMock()
        mock_manifest.files = [nc_file, jpss_spk]
        mock_manifest.configuration = {"jpss_only": True}

        mock_open_ds.return_value = MagicMock(spec=xr.Dataset, variables=["var1"])

        with pytest.raises(ValueError, match="missing required SPICE data products"):
            l1b.read_all_input_data(mock_manifest)


class TestAlgorithmUseGeoConfiguration:
    def test_algorithm_rejects_use_geo_false_and_jpss_only(self, tmp_path, monkeypatch):
        """Mutually exclusive manifest flags raise before processing."""
        monkeypatch.setenv("PROCESSING_PATH", str(tmp_path))
        with (
            patch("libera_cam.l1b.Manifest.from_file") as mock_from_file,
            patch("libera_cam.l1b.read_all_input_data"),
        ):
            mock_from_file.return_value = Mock(
                files=[],
                configuration={"use_geo": False, "jpss_only": True},
            )
            with pytest.raises(ValueError, match="cannot both be enabled"):
                l1b.algorithm(argparse.Namespace(manifest="input.json"))

    def test_algorithm_use_geo_false_disables_geolocation(self, tmp_path, monkeypatch):
        """Explicit use_geo: false disables SPICE geolocation."""
        monkeypatch.setenv("PROCESSING_PATH", str(tmp_path))
        output_manifest = Mock()
        with (
            patch("libera_cam.l1b.Manifest.from_file") as mock_from_file,
            patch("libera_cam.l1b.Manifest.output_manifest_from_input_manifest", return_value=output_manifest),
            patch("libera_cam.l1b.read_all_input_data") as mock_read,
            patch("libera_cam.l1b.process_l1a_to_l1b") as mock_process,
            patch("libera_cam.l1b.package_l1b_product"),
            patch("libera_cam.l1b.write_data_product") as mock_write,
        ):
            mock_from_file.return_value = Mock(
                files=[],
                configuration={"use_geo": False},
            )
            mock_read.return_value = ({}, [])
            mock_processed = MagicMock(spec=xr.Dataset)
            mock_process.return_value = mock_processed
            mock_write.return_value = (Mock(path=Path("output.nc")), Mock(path=Path("output.json")))
            output_manifest.write.return_value = tmp_path / "out_manifest.json"
            input_manifest = mock_from_file.return_value
            l1b.algorithm(argparse.Namespace(manifest="input.json"))
            mock_read.assert_called_once_with(input_manifest)
            assert mock_process.call_args.kwargs["use_geo"] is False
            assert mock_process.call_args.kwargs["jpss_only_mode"] is False

    def test_algorithm_passes_jpss_only_mode(self, tmp_path, monkeypatch):
        """jpss_only in configuration is forwarded to process_l1a_to_l1b."""
        monkeypatch.setenv("PROCESSING_PATH", str(tmp_path))
        output_manifest = Mock()
        with (
            patch("libera_cam.l1b.Manifest.from_file") as mock_from_file,
            patch("libera_cam.l1b.Manifest.output_manifest_from_input_manifest", return_value=output_manifest),
            patch("libera_cam.l1b.read_all_input_data") as mock_read,
            patch("libera_cam.l1b.process_l1a_to_l1b") as mock_process,
            patch("libera_cam.l1b.package_l1b_product"),
            patch("libera_cam.l1b.write_data_product") as mock_write,
        ):
            mock_from_file.return_value = Mock(files=[], configuration={"jpss_only": True})
            mock_read.return_value = ({}, ["/tmp/jpss.bsp", "/tmp/jpss.bc"])
            mock_processed = MagicMock(spec=xr.Dataset)
            mock_process.return_value = mock_processed
            mock_write.return_value = (Mock(path=Path("output.nc")), Mock(path=Path("output.json")))
            output_manifest.write.return_value = tmp_path / "out_manifest.json"
            l1b.algorithm(argparse.Namespace(manifest="input.json"))
            assert mock_process.call_args.kwargs["jpss_only_mode"] is True

    def test_algorithm_omitted_use_geo_defaults_to_true(self, tmp_path, monkeypatch):
        """Omitting use_geo from configuration defaults to production geolocation."""
        monkeypatch.setenv("PROCESSING_PATH", str(tmp_path))
        output_manifest = Mock()
        with (
            patch("libera_cam.l1b.Manifest.from_file") as mock_from_file,
            patch("libera_cam.l1b.Manifest.output_manifest_from_input_manifest", return_value=output_manifest),
            patch("libera_cam.l1b.read_all_input_data") as mock_read,
            patch("libera_cam.l1b.process_l1a_to_l1b") as mock_process,
            patch("libera_cam.l1b.package_l1b_product"),
            patch("libera_cam.l1b.write_data_product") as mock_write,
        ):
            mock_from_file.return_value = Mock(files=[], configuration={})
            mock_read.return_value = ({}, [])
            mock_processed = MagicMock(spec=xr.Dataset)
            mock_process.return_value = mock_processed
            mock_write.return_value = (Mock(path=Path("output.nc")), Mock(path=Path("output.json")))
            output_manifest.write.return_value = tmp_path / "out_manifest.json"
            input_manifest = mock_from_file.return_value
            l1b.algorithm(argparse.Namespace(manifest="input.json"))
            mock_read.assert_called_once_with(input_manifest)
            assert mock_process.call_args.kwargs["use_geo"] is True
            assert mock_process.call_args.kwargs["jpss_only_mode"] is False

    def test_algorithm_missing_processing_path(self, tmp_path, monkeypatch):
        """Test error when PROCESSING_PATH is not set."""
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("libera_cam.l1b.Manifest.from_file") as mock_from_file,
        ):
            mock_from_file.return_value = Mock(files=[], configuration={})
            with pytest.raises(ValueError, match="PROCESSING_PATH environment variable is not set"):
                l1b.algorithm(argparse.Namespace(manifest="input.json"))


CT_VIDEO_6MIN_TRIMMED = DataProductIdentifier.l1a_icie_nom_hk_ct_video_6min_trimmed
CT_VIDEO_6MIN_STEP = "cal-combine-ct-video-6min"
DITL_WFOV_FILENAME = "LIBERA_L1A_WFOV-SCI-DECODED_V5-10-6_20280212T034136_20280212T034141_R20260904T171104000000.nc"
KERNEL_FILENAME = "LIBERA_SPICE_JPSS-CK_V5-4-2_20280212T000000_20280212T235959_R20260106T200637000000.bc"


def _product_filename(level: str, product: DataProductIdentifier) -> str:
    return f"LIBERA_{level}_{product.value}_V1-0-0_20280212T034140_20280212T034142_R20261201T183229803414.nc"


TRIMMED_FILENAME = _product_filename("L1A", CT_VIDEO_6MIN_TRIMMED)


def _ns(text: str) -> np.datetime64:
    return np.datetime64(text, "ns")


class TestCalibrationEventDispatch:
    """The dispatch reads only filenames and configuration, so a bad manifest fails before any file opens."""

    def test_daily_manifest_is_not_a_calibration_event(self):
        manifest = Mock(files=[DITL_WFOV_FILENAME, KERNEL_FILENAME], configuration={})
        assert l1b._calibration_event(manifest) is None

    def test_daily_manifest_with_use_geo_false_skips_kernel_names(self):
        """Kernels are not parsed, as read_all_input_data skips them under use_geo: false."""
        manifest = Mock(files=[DITL_WFOV_FILENAME, "orbit.bc"], configuration={"use_geo": False})
        assert l1b._calibration_event(manifest) is None

    def test_camera_event_returns_its_obsid_and_files(self):
        manifest = Mock(
            files=[DITL_WFOV_FILENAME, KERNEL_FILENAME, TRIMMED_FILENAME],
            configuration={"processing_step_id": CT_VIDEO_6MIN_STEP},
        )
        spec, trimmed_filename, wfov_filename = l1b._calibration_event(manifest)
        assert spec == get_trimmed_obsid_spec(CT_VIDEO_6MIN_TRIMMED)
        assert (trimmed_filename, wfov_filename) == (TRIMMED_FILENAME, DITL_WFOV_FILENAME)

    @pytest.mark.parametrize(
        ("files", "configuration", "error", "match"),
        [
            pytest.param(
                [DITL_WFOV_FILENAME, TRIMMED_FILENAME],
                {},
                ValueError,
                f"processing_step_id'\\] is None; .* runs on '{CT_VIDEO_6MIN_STEP}'",
                id="step-missing",
            ),
            pytest.param(
                [DITL_WFOV_FILENAME, TRIMMED_FILENAME],
                {"processing_step_id": "cal-combine-ct-video-12min"},
                ValueError,
                f"is 'cal-combine-ct-video-12min'; .* runs on '{CT_VIDEO_6MIN_STEP}'",
                id="step-wrong",
            ),
            pytest.param(
                [DITL_WFOV_FILENAME],
                {"processing_step_id": CT_VIDEO_6MIN_STEP},
                ValueError,
                "camera calibration step .* holds no TRIMMED NOM-HK product",
                id="step-without-trimmed",
            ),
            pytest.param(
                [
                    DITL_WFOV_FILENAME,
                    TRIMMED_FILENAME,
                    _product_filename("L1A", DataProductIdentifier.l1a_icie_nom_hk_ct_video_12min_trimmed),
                ],
                {"processing_step_id": CT_VIDEO_6MIN_STEP},
                ValueError,
                "holds 2 calibration event products",
                id="two-trimmed",
            ),
            pytest.param(
                [DITL_WFOV_FILENAME, _product_filename("L1A", DataProductIdentifier.l1a_icie_nom_hk_gain_trimmed)],
                {"processing_step_id": "cal-combine-gain"},
                ValueError,
                "libera_cam processes camera calibration events only",
                id="radiometer-trimmed",
            ),
            pytest.param(
                [DITL_WFOV_FILENAME, _product_filename("CAL", DataProductIdentifier.cal_ct_video_6min)],
                {"processing_step_id": CT_VIDEO_6MIN_STEP},
                KeyError,
                "'cal_ct_video_6min' is not a TRIMMED ProductID",
                id="cal-product",
            ),
            pytest.param(
                [TRIMMED_FILENAME],
                {"processing_step_id": CT_VIDEO_6MIN_STEP},
                ValueError,
                "exactly one WFOV-SCI-DECODED file; the manifest holds 0",
                id="no-wfov",
            ),
            pytest.param(
                [DITL_WFOV_FILENAME, DITL_WFOV_FILENAME.replace("R20260904", "R20260905"), TRIMMED_FILENAME],
                {"processing_step_id": CT_VIDEO_6MIN_STEP},
                ValueError,
                "exactly one WFOV-SCI-DECODED file; the manifest holds 2",
                id="two-wfov",
            ),
        ],
    )
    def test_bad_calibration_manifest_raises(self, files, configuration, error, match):
        with pytest.raises(error, match=match):
            l1b._calibration_event(Mock(files=files, configuration=configuration))

    def test_algorithm_raises_before_reading_inputs(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PROCESSING_PATH", str(tmp_path))
        with (
            patch("libera_cam.l1b.Manifest.from_file") as mock_from_file,
            patch("libera_cam.l1b.read_all_input_data") as mock_read,
        ):
            mock_from_file.return_value = Mock(
                files=[DITL_WFOV_FILENAME, TRIMMED_FILENAME],
                configuration={"processing_step_id": "cal-combine-ct-video-12min"},
            )
            with pytest.raises(ValueError, match="runs on"):
                l1b.algorithm(argparse.Namespace(manifest="input.json"))
        mock_read.assert_not_called()


class TestEventWindow:
    @staticmethod
    def _trimmed(*times: str) -> xr.Dataset:
        return xr.Dataset(coords={"PACKET_ICIE_TIME": ("PACKET", np.array(times, dtype="datetime64[ns]"))})

    def test_window_is_the_full_precision_packet_time_range(self):
        trimmed = self._trimmed("2028-02-12T03:41:40.123456", "2028-02-12T03:41:42.500000")
        start, end = l1b._event_window(trimmed, DITL_WFOV_FILENAME)
        assert (start, end) == (_ns("2028-02-12T03:41:40.123456"), _ns("2028-02-12T03:41:42.500000"))

    @pytest.mark.parametrize(
        "times",
        [
            ("2028-02-11T23:49:59", "2028-02-11T23:55:00"),
            ("2028-02-12T23:55:00", "2028-02-13T00:10:01"),
        ],
        ids=["before-window", "past-window"],
    )
    def test_window_outside_the_files_day_window_raises(self, times):
        with pytest.raises(ValueError, match="events spanning two daily files are not supported"):
            l1b._event_window(self._trimmed(*times), DITL_WFOV_FILENAME)

    def test_window_in_the_day_buffer_passes(self):
        trimmed = self._trimmed("2028-02-12T23:55:00", "2028-02-13T00:10:00")
        assert l1b._event_window(trimmed, DITL_WFOV_FILENAME)[1] == _ns("2028-02-13T00:10:00")


class TestSelectEventFrames:
    """DITL_3min holds three VIDEO frames: a pair at 03:41:36.049631 and one at 03:41:41.096458."""

    @pytest.fixture
    def cam_dataset(self, test_ditl_l1a_file_path):
        return read_l1a_cam_data(xr.open_dataset(test_ditl_l1a_file_path))

    def test_keeps_only_the_frames_in_the_window(self, cam_dataset):
        event = l1b._select_event_frames(cam_dataset, (_ns("2028-02-12T03:41:40"), _ns("2028-02-12T03:41:42")))
        np.testing.assert_array_equal(event["camera_time"].values, [_ns("2028-02-12T03:41:41.096458")])
        np.testing.assert_array_equal(event["l1a_row"].values, [2])
        assert event["l1a_row"].attrs == cam_dataset["l1a_row"].attrs

    def test_window_edges_are_inclusive(self, cam_dataset):
        frame_time = _ns("2028-02-12T03:41:41.096458")
        event = l1b._select_event_frames(cam_dataset, (frame_time, frame_time))
        assert event.sizes["camera_time"] == 1

    def test_no_frame_in_the_window_raises(self, cam_dataset):
        with pytest.raises(
            ValueError, match="No camera frame has CAMERA_TIME in the calibration event window 2028-02-12T03:41:37"
        ):
            l1b._select_event_frames(cam_dataset, (_ns("2028-02-12T03:41:37"), _ns("2028-02-12T03:41:40")))

    def test_no_frames_at_all_raises(self):
        with pytest.raises(ValueError, match="0 frames in the WFOV-SCI-DECODED file"):
            l1b._select_event_frames(xr.Dataset(), (_ns("2028-02-12T03:41:37"), _ns("2028-02-12T03:41:40")))

    def test_repeated_camera_time_raises(self, cam_dataset):
        with pytest.raises(ValueError, match="repeat CAMERA_TIME \\['2028-02-12T03:41:36.049631000'\\]"):
            l1b._select_event_frames(cam_dataset, (_ns("2028-02-12T03:41:35"), _ns("2028-02-12T03:41:42")))

    def test_process_l1a_to_l1b_applies_the_window(self, test_ditl_l1a_file_path):
        all_input = {DITL_WFOV_FILENAME: xr.open_dataset(test_ditl_l1a_file_path)}
        window = (_ns("2028-02-12T03:41:40"), _ns("2028-02-12T03:41:42"))
        result = l1b.process_l1a_to_l1b(all_input, [], use_geo=False, event_window=window)
        np.testing.assert_array_equal(result["camera_time"].values, [_ns("2028-02-12T03:41:41.096458")])


class TestCalibrationEventProductDefinition:
    def test_definition_is_the_union_under_the_cal_product(self):
        spec = get_trimmed_obsid_spec(CT_VIDEO_6MIN_TRIMMED)
        definition = l1b._calibration_event_product_definition(spec)
        cam = LiberaDataProductDefinition.from_yaml(product_config_path)
        nom_hk = get_trimmed_nom_hk_product_definition(CT_VIDEO_6MIN_TRIMMED)

        assert definition.attributes["ProductID"] == spec.cal_product.value
        assert set(definition.coordinates) == set(cam.coordinates) | set(nom_hk.coordinates)
        assert set(definition.variables) == set(cam.variables) | set(nom_hk.variables)
        assert "input_files" in definition.dynamic_attributes
        assert "Geolocation_Mode" in definition.attributes

    def test_shared_name_raises(self):
        spec = get_trimmed_obsid_spec(CT_VIDEO_6MIN_TRIMMED)
        nom_hk = get_trimmed_nom_hk_product_definition(CT_VIDEO_6MIN_TRIMMED)
        cam = LiberaDataProductDefinition.from_yaml(product_config_path)
        clashing = nom_hk.model_copy(update={"variables": {**nom_hk.variables, "Radiance": cam.variables["Radiance"]}})
        with (
            patch("libera_cam.l1b.get_trimmed_nom_hk_product_definition", return_value=clashing),
            pytest.raises(ValueError, match="share names: \\['Radiance'\\]"),
        ):
            l1b._calibration_event_product_definition(spec)


def test_video_event_writes_nothing(generate_input_manifest, make_trimmed_nom_hk, tmp_path, monkeypatch):
    """A VIDEO-mode event raises on its repeated CAMERA_TIME before anything is written."""
    trimmed = make_trimmed_nom_hk(CT_VIDEO_6MIN_TRIMMED, ["2028-02-12T03:41:35", "2028-02-12T03:41:42"])
    manifest_path = generate_input_manifest(
        {"use_geo": False, "processing_step_id": CT_VIDEO_6MIN_STEP}, extra_files=[trimmed]
    )
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setenv("PROCESSING_PATH", str(output_dir))
    with pytest.raises(ValueError, match="repeat CAMERA_TIME"):
        l1b.algorithm(argparse.Namespace(manifest=str(manifest_path)))
    assert not list(output_dir.glob("*.nc"))


def test_calibration_event_writes_the_cal_product(generate_input_manifest, make_trimmed_nom_hk, tmp_path, monkeypatch):
    """An event writes its frames under the CAL product, with the TRIMMED variables and every input named."""
    trimmed = make_trimmed_nom_hk(CT_VIDEO_6MIN_TRIMMED, ["2028-02-12T03:41:40", "2028-02-12T03:41:42"])
    manifest_path = generate_input_manifest(
        {"use_geo": False, "processing_step_id": CT_VIDEO_6MIN_STEP}, extra_files=[trimmed]
    )
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setenv("PROCESSING_PATH", str(output_dir))
    output_manifest = Manifest.from_file(l1b.algorithm(argparse.Namespace(manifest=str(manifest_path))))

    (product_path,) = [file for file in output_manifest.files if Path(file).suffix == ".nc"]
    with xr.open_dataset(product_path) as product, xr.open_dataset(trimmed) as trimmed_dataset:
        assert product.attrs["ProductID"] == "CT-VIDEO-6MIN"
        np.testing.assert_array_equal(product["CAMERA_TIME"].values, [_ns("2028-02-12T03:41:41.096458")])
        for name in trimmed_dataset.variables:
            assert product[name].dtype == trimmed_dataset[name].dtype, name
            np.testing.assert_array_equal(product[name].values, trimmed_dataset[name].values, err_msg=name)
        assert len(product.attrs["input_files"]) == 5
        assert trimmed.name in product.attrs["input_files"]
