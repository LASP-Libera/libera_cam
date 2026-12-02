"""L1b processing code libera WFOV camera"""

# Standard
import argparse
import logging
import os
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import dask
import numpy as np
import xarray as xr
from cloudpathlib import AnyPath, S3Path
from dask.distributed import Client
from libera_utils import Manifest, obsids
from libera_utils.constants import DataProductIdentifier
from libera_utils.io.filenaming import LiberaDataProductFilename
from libera_utils.io.netcdf import write_libera_data_product
from libera_utils.io.product_definition import LiberaDataProductDefinition
from libera_utils.l1a.day_window import day_bounds
from libera_utils.l1a.nom_hk_trim import get_trimmed_nom_hk_product_definition
from libera_utils.obsids import ObsIdKind, ObsIdSpec

from libera_cam.camera import convert_dn_to_radiance
from libera_cam.config import product_config_path
from libera_cam.geolocation import (
    GeolocationKernelConfig,
    add_frame_geometry_to_dataset,
    add_geolocation_to_dataset,
    add_placeholder_frame_geometry_to_dataset,
    add_placeholder_geolocation_to_dataset,
)
from libera_cam.image_parsing.read_l1a_cam_data import read_l1a_cam_data
from libera_cam.packaging import package_l1b_product
from libera_cam.version import version as libera_cam_version

logger = logging.getLogger(__name__)

_ALLOWED_DASK_SCHEDULERS = frozenset({"synchronous", "distributed"})
_USE_DASK_DASHBOARD = False  # Set to True to enable Dask dashboard for debugging; requires distributed scheduler
_DASK_DASHBOARD_SESSION_TOKEN_EXPIRATION_MS = 3_600_000
_DEFAULT_DASK_NUM_WORKERS = 7
_DEFAULT_DASK_MEMORY_LIMIT = "8GB"

# Required dynamic SPICE inputs keyed by Libera data product id (see libera_utils.constants).
_REQUIRED_SPICE_JPSS_ONLY: tuple[DataProductIdentifier, ...] = (
    DataProductIdentifier.spice_jpss_spk,
    DataProductIdentifier.spice_jpss_ck,
)
# Furnish order: azimuth CK before JPSS CK. ELSCAN-CK is not used by WFOV camera geolocation.
_REQUIRED_SPICE_PRODUCTION: tuple[DataProductIdentifier, ...] = (
    DataProductIdentifier.spice_az_ck,
    DataProductIdentifier.spice_jpss_spk,
    DataProductIdentifier.spice_jpss_ck,
)


def _require_spice_inputs(
    spice_files: dict[DataProductIdentifier, str],
    required: tuple[DataProductIdentifier, ...],
) -> None:
    missing = [product_id for product_id in required if product_id not in spice_files]
    if missing:
        labels = ", ".join(str(product_id) for product_id in missing)
        raise ValueError(f"Input manifest missing required SPICE data products: {labels}")


def _calibration_event(input_manifest: Manifest) -> tuple[ObsIdSpec, str, str] | None:
    """Identify a camera calibration event manifest from its filenames, before any file is opened.

    A manifest holding a TRIMMED NOM-HK product is a camera calibration event. Its
    ``configuration["processing_step_id"]`` must name that TRIMMED product's combiner step: on a
    shared step function it is the only signal of which step the image runs.

    Parameters
    ----------
    input_manifest : Manifest
        The input manifest. Only its ``.nc`` filenames and its configuration are read.

    Returns
    -------
    tuple of (ObsIdSpec, str, str) or None
        The event's ObsID, the TRIMMED filename and the WFOV-SCI-DECODED filename, as listed in the
        manifest; None for a manifest with no calibration event product, which is a daily L1B run.

    Raises
    ------
    ValueError
        If the manifest holds more than one calibration event product, a radiometer TRIMMED product,
        a ``processing_step_id`` other than the TRIMMED product's combiner step, or not exactly one
        WFOV-SCI-DECODED file; or if it holds no TRIMMED product but its ``processing_step_id`` names
        a camera calibration step.
    KeyError
        If the calibration event product is a CAL product rather than a TRIMMED one.
    """
    # TODO[LIBSDC-953]: read a typed Manifest.processing_step_id once libera_utils provides one.
    step_id = input_manifest.configuration.get("processing_step_id")
    event_files: list[tuple[str, DataProductIdentifier]] = []
    wfov_files: list[str] = []
    for filename in input_manifest.files:
        if not filename.endswith(".nc"):
            continue
        product_id = LiberaDataProductFilename.from_file_path(filename).data_product_id
        if obsids.is_calibration_event_product(product_id):
            event_files.append((filename, product_id))
        elif product_id is DataProductIdentifier.l1a_icie_wfov_sci_decoded:
            wfov_files.append(filename)

    if not event_files:
        camera_steps = {
            obsids.get_combiner_step(spec.trimmed_product).value
            for spec in obsids.iter_trim_eligible()
            if spec.kind is ObsIdKind.CAM_CAL
        }
        if step_id in camera_steps:
            raise ValueError(
                f"configuration['processing_step_id'] is the camera calibration step {step_id!r}, "
                "but the manifest holds no TRIMMED NOM-HK product"
            )
        return None

    if len(event_files) > 1:
        raise ValueError(
            f"Input manifest holds {len(event_files)} calibration event products; a calibration run takes "
            f"exactly one TRIMMED NOM-HK product: {[name for name, _ in event_files]}"
        )
    trimmed_filename, trimmed_product = event_files[0]
    spec = obsids.get_trimmed_obsid_spec(trimmed_product)
    if spec.kind is not ObsIdKind.CAM_CAL:
        raise ValueError(
            f"{trimmed_product.value} belongs to {spec.kind} ObsID {spec.obsid}; libera_cam processes camera "
            "calibration events only"
        )
    expected_step = obsids.get_combiner_step(trimmed_product).value
    if step_id != expected_step:
        raise ValueError(
            f"configuration['processing_step_id'] is {step_id!r}; the TRIMMED product {trimmed_product.value} "
            f"runs on {expected_step!r}"
        )
    if len(wfov_files) != 1:
        raise ValueError(
            f"A camera calibration run takes exactly one WFOV-SCI-DECODED file; the manifest holds "
            f"{len(wfov_files)}: {wfov_files}"
        )
    return spec, trimmed_filename, wfov_files[0]


def _event_window(trimmed: xr.Dataset, wfov_filename: str) -> tuple[np.datetime64, np.datetime64]:
    """Return the calibration event's time window, checked against the WFOV-SCI file's day window.

    Parameters
    ----------
    trimmed : xr.Dataset
        The event's TRIMMED NOM-HK dataset.
    wfov_filename : str
        The WFOV-SCI-DECODED filename the event's frames are read from.

    Returns
    -------
    tuple of numpy.datetime64
        The first and last ``PACKET_ICIE_TIME`` of the TRIMMED dataset, UTC, at full precision.

    Raises
    ------
    ValueError
        If the window is not inside the WFOV-SCI file's day window (its applicable day with
        ``DAY_BUFFER`` either side): the event's frames would span two daily files.
    """
    packet_times = trimmed["PACKET_ICIE_TIME"].values
    start, end = packet_times.min(), packet_times.max()
    day = LiberaDataProductFilename.from_file_path(wfov_filename).applicable_date
    bounds = day_bounds(day)
    # The data axes are datetime64 without a timezone; the bounds are UTC by construction.
    window_start = np.datetime64(bounds.window_start.replace(tzinfo=None), "ns")
    window_end = np.datetime64(bounds.window_end.replace(tzinfo=None), "ns")
    if start < window_start or end > window_end:
        raise ValueError(
            f"Calibration event window {start} to {end} is not inside the day window {window_start} to "
            f"{window_end} of the {day} WFOV-SCI-DECODED file; events spanning two daily files are not supported"
        )
    return start, end


def _select_event_frames(cam_dataset: xr.Dataset, event_window: tuple[np.datetime64, np.datetime64]) -> xr.Dataset:
    """Keep the frames whose ``camera_time`` lies in the event window, inclusive.

    Selecting after :func:`read_l1a_cam_data` keeps each frame's ``l1a_row``, the row of the L1A file
    the geolocation workers read.

    Parameters
    ----------
    cam_dataset : xr.Dataset
        The working camera dataset from :func:`read_l1a_cam_data`.
    event_window : tuple of numpy.datetime64
        First and last time of the event, UTC.

    Returns
    -------
    xr.Dataset
        The event's frames.

    Raises
    ------
    ValueError
        If no frame lies in the window, or the event's frames repeat a ``camera_time`` (VIDEO mode
        downlinks two images per exposure with the same time).
    """
    start, end = event_window
    if "camera_time" in cam_dataset.coords:
        times = cam_dataset["camera_time"].values
    else:
        times = np.array([], dtype="datetime64[ns]")
    in_window = (times >= start) & (times <= end)
    if not in_window.any():
        raise ValueError(
            f"No camera frame has CAMERA_TIME in the calibration event window {start} to {end} "
            f"({times.size} frames in the WFOV-SCI-DECODED file)"
        )
    event = cam_dataset.isel(camera_time=np.flatnonzero(in_window))

    # TODO[LIBSDC-707]: VIDEO-mode frames share a CAMERA_TIME until time is made a unique identifier.
    event_times, counts = np.unique(event["camera_time"].values, return_counts=True)
    duplicates = event_times[counts > 1]
    if duplicates.size:
        raise ValueError(
            f"Calibration event frames repeat CAMERA_TIME {[str(t) for t in duplicates]}; VIDEO-mode events "
            "are not supported"
        )
    logger.info(
        "Selected %d frames for the calibration event, CAMERA_TIME %s to %s",
        event.sizes["camera_time"],
        event_times[0],
        event_times[-1],
    )
    return event


def _calibration_event_product_definition(spec: ObsIdSpec) -> LiberaDataProductDefinition:
    """Build the product definition of a camera calibration event's CAL product.

    The definition holds the L1B CAM coordinates and variables and the NOM-HK L1A ones, with the
    attributes of both and ``ProductID`` set to the ObsID's CAL product.

    Raises
    ------
    ValueError
        If the two definitions share a coordinate or variable name.
    """
    cam = LiberaDataProductDefinition.from_yaml(product_config_path)
    nom_hk = get_trimmed_nom_hk_product_definition(spec.trimmed_product)
    shared = (cam.coordinates.keys() | cam.variables.keys()) & (nom_hk.coordinates.keys() | nom_hk.variables.keys())
    if shared:
        raise ValueError(f"The L1B CAM and NOM-HK product definitions share names: {sorted(shared)}")
    return cam.model_copy(
        update={
            "coordinates": {**cam.coordinates, **nom_hk.coordinates},
            "variables": {**cam.variables, **nom_hk.variables},
            "attributes": {**nom_hk.attributes, **cam.attributes, "ProductID": spec.cal_product.value},
        }
    )


def _manifest_geo_flags(input_manifest: Manifest) -> tuple[bool, bool]:
    """Return ``(use_geo, jpss_only)`` from manifest configuration."""
    cfg = input_manifest.configuration
    use_geo = bool(cfg.get("use_geo", True))
    jpss_only_mode = bool(cfg.get("jpss_only"))
    return use_geo, jpss_only_mode


def algorithm(parsed_cli_args: argparse.Namespace) -> AnyPath:
    """
    Run the L1B camera processing pipeline from an input manifest.

    Parameters
    ----------
    parsed_cli_args: argparse.Namespace
        Command line argument of the incoming manifest file

    Returns
    -------
    output_manifest: Cloudpath or Path
        The path of the output manifest as a string

    Notes
    -----
    Manifest ``configuration.use_geo`` controls geolocation behavior. When
    ``use_geo`` is false, SPICE kernel files are skipped during input read and
    the per-pixel geolocation is written as NaN. Omitting the key defaults to
    true (production SPICE geolocation). ``configuration.jpss_only`` selects
    JPSS-only SPICE geolocation (per-pixel vectors with ``LIBERA_BASE`` reference
    frame, the ``Azimuth_Motor_Position_SPICE`` variables 0 degrees) and cannot be combined with
    ``use_geo: false``.

    A manifest holding a TRIMMED NOM-HK product runs one camera calibration event: its
    ``configuration.processing_step_id`` must name the TRIMMED product's combiner step. The frames
    whose ``CAMERA_TIME`` lies between the first and last ``PACKET_ICIE_TIME`` of the TRIMMED file
    are processed as L1B and written under the ObsID's CAL product, with every TRIMMED NOM-HK
    variable unchanged and ``input_files`` naming every manifest file. The run raises on a
    radiometer or CAL product, a wrong step, not exactly one WFOV-SCI-DECODED file, an event
    outside that file's day window, no frames in the window, or a repeated ``CAMERA_TIME``.
    """
    dask_scheduler = os.getenv("DASK_SCHEDULER", "synchronous")
    if dask_scheduler not in _ALLOWED_DASK_SCHEDULERS:
        raise ValueError(
            f"DASK_SCHEDULER must be one of {sorted(_ALLOWED_DASK_SCHEDULERS)}; "
            f"got {dask_scheduler!r}. threads and processes are not supported because "
            "CSPICE/SPICE is not thread-safe within a worker process."
        )

    dask_num_workers = int(os.getenv("DASK_NUM_WORKERS", str(_DEFAULT_DASK_NUM_WORKERS)))
    if dask_scheduler == "distributed":
        logger.info("Creating distributed client and LocalCluster")
        dask_memory_limit = os.getenv("DASK_MEMORY_LIMIT", _DEFAULT_DASK_MEMORY_LIMIT)
        # avoid disconnecting from the bokeh dashboard
        bokeh_expiration_config = "distributed.scheduler.dashboard.bokeh-application.session-token-expiration"
        dask.config.set({bokeh_expiration_config: _DASK_DASHBOARD_SESSION_TOKEN_EXPIRATION_MS})
        if not _USE_DASK_DASHBOARD:
            client_ctx = Client(
                n_workers=dask_num_workers,
                threads_per_worker=1,
                memory_limit=dask_memory_limit,  # per worker
                dashboard_address=None,
            )
        else:
            client_ctx = Client(
                n_workers=dask_num_workers,
                threads_per_worker=1,
                memory_limit=dask_memory_limit,  # per worker
            )
        logger.info(f"Dask number of workers {dask_num_workers}, Dask memory limit per worker {dask_memory_limit}")
    else:
        logger.info(f"Proceeding with Dask scheduler {dask_scheduler}")
        dask.config.set(scheduler=dask_scheduler)
        client_ctx = nullcontext()

    with client_ctx as client:
        if client is not None and _USE_DASK_DASHBOARD:
            client.forward_logging()
            logger.info(f"Dask dashboard URL: {client.dashboard_link}")

        # Set the output location to write to in the output dropbox
        dropbox_path = os.getenv("PROCESSING_PATH")
        if not dropbox_path:
            raise ValueError("PROCESSING_PATH environment variable is not set")

        logger.info("Reading the input manifest file")
        # Step 1: Read and use the Input Manifest
        logger.info("Step 1: Reading the input manifest file")
        input_manifest = Manifest.from_file(parsed_cli_args.manifest)
        logger.info(f"Loaded manifest with {len(input_manifest.files)} files")
        use_geo, jpss_only_mode = _manifest_geo_flags(input_manifest)
        if not use_geo and jpss_only_mode:
            raise ValueError("use_geo: false and jpss_only cannot both be enabled")
        if not use_geo:
            logger.info("use_geo is false: placeholder geolocation will be used.")
        if jpss_only_mode:
            logger.info("jpss_only mode detected: LIBERA_BASE per-pixel geolocation will be used.")
        calibration_event = _calibration_event(input_manifest)

        # Step 2: Read and store ALL input data from manifest files
        logger.info("Step 2: Reading all input data from manifest files")
        l1a_data, dynamic_kernel_sources = read_all_input_data(input_manifest)
        event_window = None
        if calibration_event is not None:
            spec, trimmed_filename, wfov_filename = calibration_event
            trimmed = l1a_data[trimmed_filename]
            event_window = _event_window(trimmed, wfov_filename)
            logger.info(
                "Calibration event: ObsID %d, %s to %s, window %s to %s",
                spec.obsid,
                spec.trimmed_product.value,
                spec.cal_product.value,
                *event_window,
            )

        # Step 3: Calculate science data variables (YOUR SCIENCE GOES HERE)
        logger.info("Step 3: Calculating science data variables")
        processed_data = process_l1a_to_l1b(
            l1a_data,
            dynamic_kernel_sources,
            use_geo=use_geo,
            jpss_only_mode=jpss_only_mode,
            event_window=event_window,
        )

        # Steps 4: Store data with metadata and write to output folder
        logger.info("Step 4: Creating and writing data product")
        # This is where the Dask compute happens. Under the distributed scheduler the workers compress the
        # per-pixel variables' chunks and the client process stores them; otherwise HDF5 compresses as it writes.
        start = datetime.now()
        packaged_data = package_l1b_product(processed_data)
        if calibration_event is None:
            product_definition = LiberaDataProductDefinition.from_yaml(product_config_path)
        else:
            trimmed = trimmed.load()
            for name in trimmed.variables:
                trimmed[name].encoding = {}
            packaged_data = xr.merge([packaged_data, trimmed], combine_attrs="override")
            packaged_data.attrs["input_files"] = [AnyPath(filename).name for filename in input_manifest.files]
            product_definition = _calibration_event_product_definition(spec)
        output_files = write_data_product(
            packaged_data,
            dropbox_path,
            compress_on_workers=client is not None,
            product_definition=product_definition,
        )
        end = datetime.now()
        logger.info(f"Wrote data product in {(end - start).total_seconds()} seconds")

        # Step 6: Create output manifest
        logger.info("Step 5: Creating output manifest")
        output_manifest = Manifest.output_manifest_from_input_manifest(input_manifest)
        # Propagate the full input configuration block so downstream users can
        # inspect processing mode, time ranges, and any other operator settings.
        output_manifest.configuration.update(input_manifest.configuration)

        # Step 7: Add data files to output manifest
        logger.info("Step 6: Adding data files to output manifest")
        # write_libera_data_product can return a single filename or a tuple
        if isinstance(output_files, list | tuple):
            for file in output_files:
                output_manifest.add_files(file.path)
        else:
            output_manifest.add_files(output_files.path)

        # Step 8: Write output manifest to output dropbox folder
        logger.info("Step 7: Writing the output manifest")
        output_manifest_filepath = output_manifest.write(dropbox_path)
        logger.info(f"Output manifest written to: {output_manifest_filepath}")

        logger.info(f"Processing complete. Output manifest: {output_manifest_filepath}")

        return output_manifest_filepath


def read_all_input_data(input_manifest: Manifest) -> tuple[dict[str, xr.Dataset], list[str]]:
    """
    Read and store all input data from manifest files.

    This function opens and validates all input NetCDF files from the manifest and stores them in a dictionary keyed by
    filename. SPICE kernel sources (.bc, .bsp) are collected in manifest order for later use with
    :meth:`~libera_utils.libera_spice.kernel_manager.KernelManager.load_libera_dynamic_kernels`, which materializes each
    source via libera_utils `KernelFileCache` (local file, S3, or HTTP(S) as supported).

    Parameters
    ----------
    input_manifest : Manifest
        The input manifest containing file information.

    Returns
    -------
    dict[str, xr.Dataset]
        Dictionary with filenames as keys and loaded xarray datasets as values.
    list[str]
        Manifest paths for dynamic SPICE kernels, in furnish order. Empty when
        ``input_manifest.configuration.use_geo`` is false and SPICE kernels are
        not required. When ``configuration.jpss_only`` is true, only JPSS-SPK
        and JPSS-CK paths are collected.

    Raises
    ------
    Exception
        If any file cannot be opened or is invalid.
    ValueError
        If duplicate SPICE data products appear in the manifest, or required
        kernels are missing when ``use_geo`` is true.

    Warnings
    --------
    Logs a warning if no data files were loaded from the manifest.

    Notes
    -----
    When ``input_manifest.configuration.use_geo`` is false, SPICE kernel files
    (.bc, .bsp) are skipped. Omitting ``use_geo`` defaults to true.
    """
    logger.info("Step 2: Reading all input data from manifest files")

    use_geo, jpss_only_mode = _manifest_geo_flags(input_manifest)
    all_data: dict[str, xr.Dataset] = {}
    spice_files: dict[DataProductIdentifier, str] = {}

    for i, filename in enumerate(input_manifest.files):
        logger.info(f"Reading file {i + 1}/{len(input_manifest.files)}: {filename}")

        try:
            if filename.endswith((".bc", ".bsp")):
                if not use_geo:
                    logger.warning(
                        "use_geo is false: skipping SPICE kernel %s",
                        filename,
                    )
                    continue

                product_id = LiberaDataProductFilename.from_file_path(filename).data_product_id
                if jpss_only_mode and product_id not in _REQUIRED_SPICE_JPSS_ONLY:
                    logger.warning(
                        "jpss_only mode: skipping SPICE file %s (%s)",
                        filename,
                        product_id,
                    )
                    continue

                if product_id in spice_files:
                    raise ValueError(
                        f"Duplicate SPICE data product {product_id} in manifest: "
                        f"{spice_files[product_id]} and {filename}"
                    )

                spice_files[product_id] = filename
                logger.info(
                    "Recorded SPICE kernel %s (%s)",
                    filename,
                    product_id,
                )
            else:
                LiberaDataProductFilename.from_file_path(filename)  # Ensure file is Libera Data Product
                anypath = AnyPath(filename)
                dataset = xr.open_dataset(anypath, decode_times=True)
                all_data[filename] = dataset
                logger.info(f"Successfully loaded dataset lazily: {filename}")
        except Exception as e:
            logger.error(f"Failed to process file {filename}: {e}", exc_info=True)
            raise

    dynamic_kernel_sources: list[str] = []
    if use_geo:
        required_spice = _REQUIRED_SPICE_JPSS_ONLY if jpss_only_mode else _REQUIRED_SPICE_PRODUCTION
        _require_spice_inputs(spice_files, required_spice)
        dynamic_kernel_sources = [spice_files[product_id] for product_id in required_spice]

    logger.info(
        "Successfully opened %d datasets and %d SPICE kernel paths",
        len(all_data),
        len(dynamic_kernel_sources),
    )

    if not all_data:
        logger.warning("No data files were loaded from manifest")

    return all_data, dynamic_kernel_sources


def _extract_camera_dataset(all_input_data: dict[str, xr.Dataset]) -> xr.Dataset:
    """
    Extract WFOV SCI DECODED camera dataset from input data.

    Searches through the input data dictionary to identify the L1A WFOV science
    dataset based on filename product id, matching the libera_rad pattern of
    keying ``read_all_input_data`` results by manifest filename.
    """
    for file_name, dataset in all_input_data.items():
        libera_filename = LiberaDataProductFilename.from_file_path(file_name)
        if libera_filename.data_product_id == DataProductIdentifier.l1a_icie_wfov_sci_decoded.value:
            return dataset

    raise ValueError("No WFOV SCI DECODED data found in input files")


def process_l1a_to_l1b(
    all_input_data: dict[str, xr.Dataset],
    dynamic_kernel_sources: Sequence[str | Path | S3Path],
    use_geo: bool = True,
    jpss_only_mode: bool = False,
    *,
    event_window: tuple[np.datetime64, np.datetime64] | None = None,
) -> xr.Dataset:
    """
    Process L1A camera data and SPICE Kernels to L1B product.

    This function coordinates the core L1A to L1B camera processing steps:
    - Parse the input L1A camera data into a working dataset
    - Convert DN to radiance (lazy when backed by Dask arrays), NaN where the camera's onboard
      pixel mask removed the pixel
    - Add the per-frame geometry under one kernel manager: the spacecraft-level fields (sub-points,
      satellite radius, inertial position and velocity, attitude quaternion, Earth-Sun distance)
      and the motor azimuth from the azimuth CK at the first and second integration, 0 degrees
      in ``jpss_only`` mode; NaN placeholders when ``use_geo`` is false
    - Add the per-pixel geolocation and surface angles (lazy Dask tasks of
      ``LIBERA_CAM_GEO_CHUNK_SIZE`` frames), against ``LIBERA_BASE`` in ``jpss_only`` mode, or
      NaN placeholders when ``use_geo`` is false. The workers load the kernels the per-frame
      step has already cached.

    Parameters
    ----------
    all_input_data : dict[str, xr.Dataset]
        Dictionary of input datasets keyed by filename. Expected to contain camera sample data and
        nominal housekeeping data.
    dynamic_kernel_sources : sequence of str, pathlib.Path, or cloudpathlib.S3Path
        Dynamic kernel sources passed through to geolocation workers via
        :class:`~libera_cam.geolocation.GeolocationKernelConfig`.
        Each source is materialized through libera_utils `KernelFileCache` inside
        :meth:`~libera_utils.libera_spice.kernel_manager.KernelManager.load_libera_dynamic_kernels`.
        May be empty when ``use_geo`` is false.
    use_geo : bool, optional
        When True (default), runs SPICE geolocation. When False, uses placeholder
        lat/lon/alt for ground-calibration processing. Set via manifest
        ``configuration.use_geo``; omitting the key is equivalent to True.
    jpss_only_mode : bool, optional
        When True, uses per-pixel geolocation with ``LIBERA_BASE`` (zero-azimuth
        approximation) and sets the ``Azimuth_Motor_Position_SPICE`` variables to 0 degrees.
        Requires ``use_geo`` True and JPSS-only SPICE kernels in the manifest.
    event_window : tuple of numpy.datetime64, optional
        First and last time of a calibration event, UTC. When set, only the frames whose
        ``camera_time`` lies in the window, inclusive, are processed.

    Returns
    -------
    xr.Dataset
        L1B product dataset, with variables defined by the L1B product definition. The global
        ``Geolocation_Mode`` attribute names the mode: ``"production"``, ``"jpss_only"`` or
        ``"use_geo_false"``.

    Raises
    ------
    ValueError
        If required input datasets (camera or housekeeping data) are not found,
        SPICE kernel sources are missing when ``use_geo`` is True, or the kernels do
        not cover the granule (spacecraft ephemeris or attitude, Sun ephemeris, or the
        azimuth CK in production mode); or, with ``event_window``, if no frame lies in the window
        or the event's frames repeat a ``camera_time``.
    RuntimeError
        If the curryer spacecraft geometry query fails outright.
    FileNotFoundError
        If the calibration data file is not found.
    """
    l1a_cam_data = _extract_camera_dataset(all_input_data)

    # Output is a tuple of (images, metadata, integration time masks)
    # cam_dataset is already chunked in read_l1a_cam_data
    cam_dataset = read_l1a_cam_data(l1a_cam_data)
    if event_window is not None:
        cam_dataset = _select_event_frames(cam_dataset, event_window)

    calibrated_images = convert_dn_to_radiance(cam_dataset.image_data, cam_dataset.integration_mask)
    calibrated_images = calibrated_images.where(cam_dataset.valid_pixel_mask)
    cam_dataset["Radiance"] = (("camera_time", "y", "x"), calibrated_images.data)

    # The per-frame spacecraft geometry and motor azimuth (eager, one value per frame), then the
    # per-pixel geolocation (lazy). The spacecraft geometry is the same in both SPICE modes: its
    # fields need only the spacecraft ephemeris and attitude, never the camera's instrument frame.
    # The azimuth needs the azimuth CK, which only production mode furnishes.
    if not use_geo:
        geolocation_mode = "use_geo_false"
        cam_dataset = add_placeholder_frame_geometry_to_dataset(cam_dataset)
        cam_dataset = add_placeholder_geolocation_to_dataset(cam_dataset)
    elif jpss_only_mode:
        geolocation_mode = "jpss_only"
        if not dynamic_kernel_sources:
            raise ValueError("SPICE kernel sources are required for geolocation when jpss_only_mode is True")
        geo_config = GeolocationKernelConfig(
            temp_dir_base=None,
            dynamic_kernel_sources=dynamic_kernel_sources,
            jpss_only=True,
        )
        cam_dataset = add_frame_geometry_to_dataset(cam_dataset, geo_config)
        cam_dataset = add_geolocation_to_dataset(cam_dataset, geo_config)
    else:
        geolocation_mode = "production"
        if not dynamic_kernel_sources:
            raise ValueError("SPICE kernel sources are required for geolocation when use_geo is True")
        geo_config = GeolocationKernelConfig(
            temp_dir_base=None,
            dynamic_kernel_sources=dynamic_kernel_sources,
        )
        cam_dataset = add_frame_geometry_to_dataset(cam_dataset, geo_config)
        cam_dataset = add_geolocation_to_dataset(cam_dataset, geo_config)

    cam_dataset.attrs["Geolocation_Mode"] = geolocation_mode
    return cam_dataset


def write_data_product(
    processed_data: xr.Dataset,
    output_path: str,
    *,
    compress_on_workers: bool,
    product_definition: LiberaDataProductDefinition,
) -> LiberaDataProductFilename:
    """
    Takes a file named in the input manifest and generates the output nectdf4 file, with tags and correct output name
    Parameters
    ----------
    processed_data: xr.Dataset
        The dataset to write
    output_path: str
        The path to write the output file to
    compress_on_workers: bool
        Whether the Dask workers of the active ``dask.distributed`` Client compress the chunks of every
        Dask-backed three-dimensional data variable, which libera-utils then stores directly
    product_definition: LiberaDataProductDefinition
        The definition the product is written against: the L1B CAM definition for a daily run, or a
        calibration event's CAL definition

    Returns
    -------
    data_product_filenames: LiberaDataProductFilename
        The valid filename of the written data product(s)

    Raises
    ------
    ValueError
        If `compress_on_workers` is True and the dataset has no Dask-backed three-dimensional data variable.
    """
    worker_compressed_variables = ()
    if compress_on_workers:
        worker_compressed_variables = tuple(
            str(name)
            for name, variable in processed_data.data_vars.items()
            if variable.ndim == 3 and variable.chunks is not None
        )
        if not worker_compressed_variables:
            raise ValueError(
                "compress_on_workers is set, but the dataset has no Dask-backed three-dimensional variable"
            )

    processed_data.attrs["algorithm_version"] = libera_cam_version()

    output_files = write_libera_data_product(
        data_product_definition=product_definition,
        data=processed_data,
        output_path=output_path,
        time_variable="CAMERA_TIME",
        worker_compressed_variables=worker_compressed_variables,
    )

    return output_files
