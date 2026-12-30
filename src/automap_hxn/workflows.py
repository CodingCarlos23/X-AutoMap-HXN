import numpy as np
import tqdm
import json
import time
import os
from pathlib import Path
from .queue import submit_and_export, submit_fine_scans_to_queue, run_fine_scans, wait_for_queue_done, build_coarse_scan_requests, export_xrf_roi_data, export_scan_params
from .loading import load_and_queue, load_params_from_json
from .utils import RM

import pandas as pd
from warnings import simplefilter
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

from bluesky_queueserver_api import BPlan

def headless_send_queue_coarse_scan(params_path, remote_seg=True, tiled_client = None):
    """
    Performs coarse scan using parameters from a single JSON config file.
    
    Args:
        params_path: Path to JSON config file containing:
                     - all beamline parameters (det_name, mot1, mot2, mot1_s, mot1_e, mot2_s, mot2_e, etc.)
                     - scan_id: Scan ID (optional, default: null)
                     - proceed_with_fine_scan: Whether to proceed with fine scans after coarse (optional, default: false)
        remote_seg: Whether to use remote segmentation (default: True)
    
    Example:
        headless_send_queue_coarse_scan('initial_scan_sim.json', remote_seg=True)
    """ 
    
    with open(params_path, 'r') as f:
        params = json.load(f)

    # Read optional parameters from JSON with nested access
    scan_id = params.get("scan_params", {}).get("scan_id")
    proceed_with_fine_scan = params.get("execution_params", {}).get("proceed_with_fine_scan", False)

    dets = params.get("scan_params", {}).get("det_name", "dets_fast")
    x_motor = params.get("scan_params", {}).get("mot1", "zpssx")
    y_motor = params.get("scan_params", {}).get("mot2", "zpssy")

    x_start = params.get("scan_params", {}).get("mot1_s", 0)
    x_end = params.get("scan_params", {}).get("mot1_e", 0)
    y_start = params.get("scan_params", {}).get("mot2_s", 0)
    y_end = params.get("scan_params", {}).get("mot2_e", 0)

    # step_size_coarse might not exist in new format, try nested access first, then fallback
    # Also try 'step_size' in scan_params as fallback
    step_size = (
        params.get("scan_params", {}).get("step_size_coarse") or 
        params.get("scan_params", {}).get("step_size") or 
        params.get("step_size_coarse", 0.25)
    )
    mot1_n = int(abs(x_end-x_start)/step_size)
    mot2_n = int(abs(y_end-y_start)/step_size)
    
    # Validate step counts
    if mot1_n == 0 or mot2_n == 0:
        raise ValueError(
            f"Coarse scan has zero steps! "
            f"mot1: {x_start} to {x_end} (n={mot1_n}), "
            f"mot2: {y_start} to {y_end} (n={mot2_n}), "
            f"step_size={step_size:.3f}. "
            f"Check scan_params in JSON config."
        )
    
    # exp_t_coarse might not exist in new format, try nested access first, then fallback
    exp_time = params.get("scan_params", {}).get("exp_t_coarse") or params.get("scan_params", {}).get("exp_t") or params.get("exp_t_coarse", 0.01)

    # Calculate center as midpoint
    cx = (x_start + x_end) / 2
    cy = (y_start + y_end) / 2
    
    print(f"[COARSE_SCAN] Range: [{x_start:.2f} to {x_end:.2f}] x [{y_start:.2f} to {y_end:.2f}]")
    print(f"[COARSE_SCAN] Step size: {step_size:.3f} μm, Points: {mot1_n} x {mot2_n}")
    print(f"[COARSE_SCAN] Center: ({cx:.2f}, {cy:.2f}), Exp time: {exp_time}s")
    
    roi = {x_motor: cx, y_motor: cy}

    RM.item_add(BPlan("piezos_to_zero"))
    
    # Pass the same config file to load_and_queue
    load_and_queue(params_path, 
                   target_id=scan_id, 
                   remote_seg=remote_seg, 
                   proceed_fine_scans=proceed_with_fine_scan,
                   tiled_client=tiled_client)


def mosaic_overlap_scan_auto_relative(beamline_params=None, initial_scan_path=None,
                                      abort_event=None, on_tile_done=None):
    '''
    # 1. Define the step size for the mosaic grid
    # Since you requested 25 um steps for the grid iteration:

    #"configs/initial_scan_sim.json"


    mosaic_overlap_scan_auto_relative(dets = None, ylen = 100, xlen = 100, overlap_per = 5, dwell = 0.01,
                         step_size = 0.25, plot_elem = ["Ni"], mll = False,
                         beamline_params="configs/initial_scan_sim.json", 
                         initial_scan_path="configs/initial_scan_sim.json", 
                         remote_seg=False, followup_fine_scan=True,
                         tiled_client = c)
    
    '''

    # Determine mode early so we can skip ZMQ entirely in simulation
    _early_params = {}
    if initial_scan_path:
        try:
            with open(initial_scan_path, 'r') as _f:
                _early_params = json.load(_f)
        except Exception as e:
            print(f"[ERROR] Could not load initial_scan_path '{initial_scan_path}': {e}")
            raise
    _mode = str(_early_params.get('execution_params', {}).get('mode', 'simulation')).lower()
    _is_real_or_offline = _mode in ('real', 'offline')
    ref_scan_id = _early_params.get('mosaic_params', {}).get('ref_scan_id')
    _proceed = _early_params.get('execution_params', {}).get('proceed_with_fine_scan', False)
    _cfg_scan_id = _early_params.get('scan_params', {}).get('scan_id')

    # ── Startup diagnostics ────────────────────────────────────────────────────
    print(f"[MOSAIC-DIAG] ═══════════════════════════════════════", flush=True)
    print(f"[MOSAIC-DIAG] Mode              : {_mode}", flush=True)
    print(f"[MOSAIC-DIAG] scan_id (config)  : {_cfg_scan_id!r}", flush=True)
    print(f"[MOSAIC-DIAG] proceed_fine_scan : {_proceed}", flush=True)
    print(f"[MOSAIC-DIAG] ref_scan_id       : {ref_scan_id!r}", flush=True)
    print(f"[MOSAIC-DIAG] on_tile_done hook : {'yes' if on_tile_done else 'none'}", flush=True)

    # ── Preflight: real mode + no DB + no scan_id = early error ───────────────
    if _mode == 'real' and _proceed and _cfg_scan_id is None:
        # Try DataBroker; if offline AND scan_id not set → fail fast with clear message
        _db_ok = False
        try:
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FTO
            def _check_db():
                from hxntools.CompositeBroker import db
                return db[-1].start['scan_id']
            with ThreadPoolExecutor(max_workers=1) as _ex:
                _db_ok = _ex.submit(_check_db).result(timeout=3) is not None
        except Exception:
            pass
        if not _db_ok:
            msg = (
                "[MOSAIC-DIAG] ✗ PREFLIGHT FAIL: mode='real', proceed_with_fine_scan=true,\n"
                "[MOSAIC-DIAG]   scan_id=null in config, AND DataBroker is offline.\n"
                "[MOSAIC-DIAG]   Fix: set scan_id in scan_params (e.g. the first tile's scan_id)\n"
                "[MOSAIC-DIAG]   OR connect to DataBroker before starting.\n"
                "[MOSAIC-DIAG]   Aborting to prevent silent failure."
            )
            print(msg, flush=True)
            raise RuntimeError(
                "real mode + proceed_with_fine_scan=true: DataBroker offline and scan_id not set "
                "in config. Set scan_id in scan_params or connect DataBroker."
            )
        print(f"[MOSAIC-DIAG] DB preflight     : ✓ online (scan_id from DB)", flush=True)
    elif _mode == 'real' and _proceed and _cfg_scan_id is not None:
        print(f"[MOSAIC-DIAG] DB preflight     : scan_id={_cfg_scan_id} in config → folder detection", flush=True)
    elif _mode == 'simulation':
        print(f"[MOSAIC-DIAG] DB preflight     : skipped (simulation mode)", flush=True)
    elif _mode == 'offline':
        print(f"[MOSAIC-DIAG] DB preflight     : skipped (offline mode)", flush=True)
    print(f"[MOSAIC-DIAG] ═══════════════════════════════════════", flush=True)

    if _is_real_or_offline:
        status = RM.status()
        if not status.get("worker_environment_exists", False):
            response = RM.environment_open()
            if not response.get("success", False):
                raise RuntimeError(f"Could not open QueueServer worker: {response.get('msg', '')}")
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                status = RM.status()
                if status.get("worker_environment_state") == "idle" and status.get("re_state") == "idle":
                    break
                time.sleep(0.25)
            else:
                raise RuntimeError("QueueServer worker did not become ready within 15 seconds.")
    else:
        print(f"[SIM] Skipping QueueServer environment check (mode={_mode})")

    if ref_scan_id and not _is_real_or_offline:
        RM.item_add(BPlan("recover_zp_csan_pos",
                          ref_scan_id,
                          zp_move_flag=0,
                          smar_move_flag=1,
                          move_base=1))
        RM.queue_start()
        wait_for_queue_done()

    try:
        if beamline_params:
            with open(beamline_params, 'r') as f:
                beamline_params_dict = json.load(f)
        else:
            beamline_params_dict = {}
    except (FileNotFoundError, json.JSONDecodeError, TypeError) as e:
        print(f"[ERROR] Failed to load beamline_params from {beamline_params}: {e}")
        raise

    # Load full params (with defaults) once for per-tile analysis
    tile_params = {}
    if initial_scan_path:
        try:
            tile_params = load_params_from_json(initial_scan_path)
        except Exception as e:
            print(f"[ERROR] Could not load tile params from '{initial_scan_path}': {e}")
            raise

    proceed_with_fine_scan = tile_params.get('execution_params', {}).get('proceed_with_fine_scan', False)
    mode = str(tile_params.get('execution_params', {}).get('mode', 'simulation')).lower()
    is_real = (mode == 'real')
    is_offline = (mode == 'offline')
    data_wd = tile_params.get('export_params', {}).get('data_wd', '.')

    _bp_mp = beamline_params_dict.get('mosaic_params', {})
    _bp_sp = beamline_params_dict.get('scan_params', {})
    xlen = float(_bp_mp.get('xlen', 100))
    ylen = float(_bp_mp.get('ylen', 100))
    overlap_per = float(_bp_mp.get('overlap_per', 0))
    step_size = float(_bp_sp.get('step_size', 0.25))
    dwell = float(_bp_mp.get('dwell', 0.01))
    mll = bool(_bp_mp.get('mll', False))
    _mot1_e = _bp_mp.get("mot1_e") or _bp_sp.get("mot1_e")
    _mot1_s = _bp_mp.get("mot1_s") or _bp_sp.get("mot1_s")
    if _mot1_e is None or _mot1_s is None:
        raise ValueError(
            "Config is missing mot1_e / mot1_s (motor range). "
            "This looks like a benchmark config, not a scan config. "
            "Use a config from configs/real_scanning/ for the coarse scan."
        )
    grid_step = _mot1_e - _mot1_s
    grid_step = grid_step * (1 - (overlap_per * 0.01))

    # 2. Generate the relative step lists
    # This creates a list of positions starting at 0 up to the length
    x_steps_raw = np.arange(grid_step//2, xlen , grid_step)
    y_steps_raw = np.arange(grid_step//2, ylen , grid_step)

    x_steps = x_steps_raw.tolist()
    y_steps = y_steps_raw.tolist()

    print(f"Grid Setup: {len(x_steps)} x {len(y_steps)} tiles.")
    print(f"Total area: {xlen}um x {ylen}um using {grid_step}um steps.")

    # Calculate estimated time (keeping your original logic)
    num_steps_fly = round(grid_step / step_size)  # tile size / pixel step (both µm)
    fly_time = (num_steps_fly**2) * dwell * 2
    total_time = (fly_time * len(x_steps) * len(y_steps)) / 60
    

    # Select motors based on MLL flag
    mot_x = "dsx" if mll else "smarx"
    mot_y = "dsy" if mll else "smary"
    fine_x = "dssx" if mll else "zpssx"
    fine_y = "dssy" if mll else "zpssy"

    # Track the last coarse-scan ID used so the offline fallback can find the
    # next available folder rather than assuming sequential IDs (fine scans
    # between coarse tiles consume IDs, e.g. 1000 → 1006 → 1015).
    _config_scan_id = tile_params.get('scan_params', {}).get('scan_id')
    _base_scan_id = int(_config_scan_id) if _config_scan_id is not None else None
    _last_tile_scan_id = (_base_scan_id - 1) if _base_scan_id is not None else -1

    # 3. Iterate over the relative steps
    for y_rel in tqdm.tqdm(y_steps, desc="Y-axis"):
        for x_rel in tqdm.tqdm(x_steps, desc="X-axis"):
            if abort_event is not None and abort_event.is_set():
                print("[MOSAIC] Abort requested — stopping queue and exiting.")
                try:
                    RM.queue_stop()
                except Exception as _e:
                    print(f"[MOSAIC] Could not stop queue: {_e}")
                return
            
            # Move motors relatively (movr) from the CURRENT position to the next step
            # Note: We use absolute moves to specific offsets for better trajectory control
            # but we define those offsets relative to where the script STARTED.
            
            tile_num = y_steps.index(y_rel) * len(x_steps) + x_steps.index(x_rel) + 1
            total_tiles = len(x_steps) * len(y_steps)
            print(f"\n[MOSAIC] Tile {tile_num}/{total_tiles}  →  smarx={x_rel:.1f}µm  smary={y_rel:.1f}µm")

            # Queue all 7 items for this tile before firing the queue once.
            # Previously headless_send_queue_coarse_scan called queue_start()
            # internally, draining the queue before the return moves were added.
            _, coarse_requests = build_coarse_scan_requests(initial_scan_path)
            if is_real or is_offline:
                RM.item_add(BPlan("move_relative", mot_x, x_rel))
                RM.item_add(BPlan("move_relative", mot_y, y_rel))
                for req in coarse_requests:
                    print(f"[MOSAIC] Queuing: {req['plan_name']} {req['plan_args']}")
                    RM.item_add(BPlan(req["plan_name"], *req["plan_args"]))
                    print(f"[MOSAIC] Queued: {req['plan_name']} {req['plan_args']}")
                RM.queue_start()
                wait_for_queue_done(abort_event=abort_event)
            else:
                print(f"[SIM] Would queue: move_relative {mot_x} {x_rel}, move_relative {mot_y} {y_rel}")
                for req in coarse_requests:
                    print(f"[SIM] Would queue: {req['plan_name']} {req['plan_args']}")
                print(f"[SIM] Would queue: mov {fine_x} 0 {fine_y} 0, return moves, queue_start")

            if abort_event is not None and abort_event.is_set():
                print("[MOSAIC] Abort requested — stopping queue and exiting.")
                try:
                    RM.queue_stop()
                except Exception as _e:
                    print(f"[MOSAIC] Could not stop queue: {_e}")
                return

            if proceed_with_fine_scan:
                scan_id = None
                db_online = False
                if is_real:
                    print("[MOSAIC] Checking beamline DB...", flush=True)
                    try:
                        from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FTO
                        def _db_scan_id():
                            from hxntools.CompositeBroker import db
                            return db[-1].start['scan_id']
                        _ex = ThreadPoolExecutor(max_workers=1)
                        _fut = _ex.submit(_db_scan_id)
                        _ex.shutdown(wait=False)
                        try:
                            scan_id = _fut.result(timeout=3)
                            db_online = True
                            print(f"[MOSAIC] DB online — scan_id={scan_id}", flush=True)
                        except _FTO:
                            print("[MOSAIC] DB offline — skipping export_scan_params and XRF export")
                    except Exception as e:
                        print(f"[MOSAIC] DB check failed: {e}")
                if scan_id is None:
                    # DB offline — require scan_id in config to locate folders.
                    if _base_scan_id is None:
                        raise RuntimeError(
                            "[MOSAIC] DB offline and no scan_id set in scan_params. "
                            "Set scan_id in the JSON config to use offline folder detection."
                        )
                    # Find the next automap_* folder in data_wd with an ID
                    # higher than the last tile — handles non-sequential IDs
                    # where fine scans consume IDs in between coarse tiles.
                    def _next_candidates():
                        return sorted(
                            int(d.name.replace("automap_", ""))
                            for d in Path(data_wd).glob("automap_*")
                            if d.is_dir()
                            and d.name.replace("automap_", "").isdigit()
                            and int(d.name.replace("automap_", "")) > _last_tile_scan_id
                        )

                    candidates = _next_candidates()
                    while not candidates:
                        if abort_event is not None and abort_event.is_set():
                            print("[MOSAIC] Abort requested while waiting for next scan folder.")
                            return
                        print(
                            f"[MOSAIC] Waiting for next scan ID folder... "
                            f"(Tile {tile_num}/{total_tiles}, above ID {_last_tile_scan_id})",
                            flush=True,
                        )
                        time.sleep(2)
                        candidates = _next_candidates()

                    scan_id = candidates[0]
                    _last_tile_scan_id = scan_id

                out_dir = os.path.join(data_wd, f"automap_{scan_id}")
                _out_path = Path(out_dir)
                if not _out_path.exists():
                    print(
                        f"[MOSAIC] Waiting for automap_{scan_id} "
                        f"(Tile {tile_num}/{total_tiles}, scan_id={scan_id})...",
                        flush=True,
                    )
                    while not _out_path.exists():
                        if abort_event is not None and abort_event.is_set():
                            print("[MOSAIC] Abort requested while waiting for scan folder.")
                            return
                        time.sleep(2)
                        print(f"[MOSAIC] Still waiting for automap_{scan_id}...", flush=True)
                    print(f"[MOSAIC] automap_{scan_id} found — continuing.", flush=True)
                os.makedirs(out_dir, exist_ok=True)
                tile_params['out_dir'] = out_dir

                ep = tile_params.get('export_params', {})
                _elem_list = ep.get('elem_list', [])
                if _elem_list and isinstance(_elem_list[0], list):
                    _elem_list = list(set(e for sub in _elem_list for e in sub))
                _norm = ep.get('export_norm', 'sclr1_ch4')
                _zp_flag = bool(tile_params.get('scan_params', {}).get('zp_move_flag', True))

                scan_params_data = None

                if db_online:
                    print("[MOSAIC] Online — running export_scan_params", flush=True)
                    try:
                        scan_params_data = export_scan_params(scan_id, zp_flag=_zp_flag, save_to=out_dir)
                    except Exception as _e:
                        print(f"[MOSAIC] export_scan_params failed: {_e}")
                else:
                    print("[MOSAIC] Offline — skipping export_scan_params")

                # Override calibration in tile_params with real values from scan metadata
                if scan_params_data:
                    _step = scan_params_data.get('step_size')
                    _si = scan_params_data.get('start_doc', {}).get('scan', {}).get('scan_input', [])
                    _x_start = _si[0] if len(_si) >= 1 else None
                    _y_start = _si[3] if len(_si) >= 4 else None
                    if 'calibration_params' not in tile_params:
                        tile_params['calibration_params'] = {}
                    if _step is not None:
                        tile_params['calibration_params']['microns_per_pixel_x'] = _step
                        tile_params['calibration_params']['microns_per_pixel_y'] = _step
                    if _x_start is not None:
                        tile_params['calibration_params']['true_origin_x'] = _x_start
                    if _y_start is not None:
                        tile_params['calibration_params']['true_origin_y'] = _y_start
                    print(f"[MOSAIC] Calibration from scan — step_size={_step}, x_start={_x_start}, y_start={_y_start}")

                if db_online:
                    print(f"[MOSAIC] Online — exporting XRF ROI data (scan_id={scan_id}, elems={_elem_list})...")
                    try:
                        export_xrf_roi_data(scan_id, norm=_norm, elem_list=_elem_list, wd=out_dir, remote_seg=False)
                    except Exception as _e:
                        print(f"[MOSAIC] export_xrf_roi_data failed: {_e}")
                else:
                    print("[MOSAIC] Offline — skipping XRF ROI export")

                print(f"[MOSAIC] Analyzing tile (scan_id={scan_id}, out_dir={out_dir})...")
                try:
                    from .analysis import analyze_data_local
                    result = analyze_data_local(scan_id=scan_id, params=tile_params)

                    # ── on_tile_done hook (injected by web UI for VLM per-tile) ──────────
                    # Called after detection, before fine scan submission.
                    # Return a modified result dict to override fine_scans_tables,
                    # or return None to use the OpenCV results unchanged.
                    if on_tile_done is not None and result is not None:
                        try:
                            _override = on_tile_done(out_dir, scan_id, tile_num, total_tiles, result)
                            if _override is not None:
                                print(f"[MOSAIC] on_tile_done override accepted for tile {tile_num}", flush=True)
                                result = _override
                        except Exception as _cbe:
                            print(f"[MOSAIC] on_tile_done error (tile {tile_num}): {_cbe} — using OpenCV results", flush=True)
                    # ── end hook ──────────────────────────────────────────────────────────

                    if result and 'fine_scans_tables' in result:
                        unions_only = tile_params.get('segmentation_params', {}).get('unions_only', True)
                        if unions_only:
                            fine_tables = {
                                group: df[df['label'].str.startswith('Union Box')]
                                for group, df in result['fine_scans_tables'].items()
                            }
                            fine_tables = {g: df for g, df in fine_tables.items() if not df.empty}
                            label = "union"
                        else:
                            fine_tables = {g: df for g, df in result['fine_scans_tables'].items() if not df.empty}
                            label = "blob"

                        if fine_tables:
                            n = sum(len(df) for df in fine_tables.values())
                            print(f"[MOSAIC] {n} {label}(s) found — queuing fine scans...")
                            submit_fine_scans_to_queue(
                                initial_scan_path, scan_id, out_dir,
                                tile_params['execution_params'],
                                fine_scans_tables=fine_tables,
                                abort_event=abort_event,
                            )
                            run_fine_scans(is_real or is_offline, abort_event=abort_event)
                            RM.item_add(BPlan("mov", fine_x, 0, fine_y, 0))
                            RM.item_add(BPlan("move_relative", mot_x, -x_rel))
                            RM.item_add(BPlan("move_relative", mot_y, -y_rel))
                            RM.queue_start()
                            wait_for_queue_done(abort_event=abort_event)
                        else:
                            print(f"[MOSAIC] No {label}s detected in this tile — moving to next tile.")
                    else:
                        print("[MOSAIC] No particles detected in this tile — moving to next tile.")
                except Exception as e:
                    print(f"[MOSAIC] Tile analysis failed: {e}")