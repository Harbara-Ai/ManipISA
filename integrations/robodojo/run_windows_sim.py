"""Launch the unmodified RoboDojo evaluator on Windows against a WSL policy server.

Default mode uses the task's native repeat count; it does not run every task.
--one-episode explicitly selects one diagnostic episode via official EVAL_NUM.
WebSocket clients use the official defaults without monkey-patching.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import importlib.util
import importlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys


WORK = Path(__file__).resolve().parent
PROJECT = WORK.parents[1]
POLICY = "ManipISA"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=PROJECT,
                        help="ManipISA checkout directory")
    parser.add_argument("--task", default="stack_bowls")
    parser.add_argument("--host", default="127.0.0.2", help="WSL policy server address")
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--seed", type=int, default=0, help="Official evaluator policy seed")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--graphics-api", choices=("native", "d3d12"), default="native",
                        help="Explicit Windows rendering compatibility option; native preserves the Isaac Lab default")
    parser.add_argument("--sync-physics-to-usd", action="store_true",
                        help="Publish physical transforms to USD for rendering when the task uses CPU simulation without Fabric")
    parser.add_argument("--cpu-threads", type=int, choices=range(1, 33),
                        help="Optional Kit worker thread count for local resource compatibility")
    parser.add_argument("--windows-physx-monitor", action="store_true",
                        help="Use the opt-in Windows host adapter for the pinned official PhysX monitor")
    parser.add_argument("--windows-physx-capture", type=Path,
                        help="Parent-owned merged stdout/stderr regular file for Windows PhysX monitoring")
    parser.add_argument("--overlay", type=Path, action="append", default=[],
                        help="Additional isolated dependency directory; repeatable")
    parser.add_argument("--protocol-deps", type=Path,
                        help="Optional Windows WebSocket dependency overlay (higher import priority)")
    parser.add_argument("--accept-eula", action="store_true",
                        help="Confirm acceptance of the NVIDIA Omniverse EULA for this run")
    parser.add_argument("--isaaclab-source", type=Path,
                        help="Optional IsaacLab checkout instead of the installed package")
    parser.add_argument("--curobo-source", type=Path,
                        help="Optional cuRobo checkout; defaults to RoboDojo/third_party/curobo")
    repeats = parser.add_mutually_exclusive_group()
    repeats.add_argument("--full", action="store_true",
                         help="Use native repeat count for this task (already the default)")
    repeats.add_argument("--one-episode", action="store_true",
                         help="Explicit diagnostic: use the official EVAL_NUM=1 option")
    parser.add_argument("--check-only", action="store_true", help="Preflight only; do not launch Isaac Sim")
    parser.add_argument("--trace-execution", action="store_true",
                        help="Host-only IK/joint/pose audit; does not change the official control chain")
    parser.add_argument("--check-imports", action="store_true", help="Import non-Isaac simulation dependencies during preflight")
    parser.add_argument("--output", type=Path, help="New directory for the launcher manifest")
    return parser.parse_args(argv)


def _inside(path, parent):
    return path == parent or parent in path.parents


def _add_no_proxy(host):
    for key in ("NO_PROXY", "no_proxy"):
        values = [v for v in os.environ.get(key, "").split(",") if v]
        for value in ("127.0.0.1", "localhost", "::1", "[::1]", host):
            if value not in values:
                values.append(value)
        os.environ[key] = ",".join(values)


def _memory_status():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load_percent", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ("physical_total", "physical_available", "commit_limit",
                "commit_available", "virtual_total", "virtual_available", "extended_available")]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return {name: getattr(status, name) for name, _ in status._fields_ if name != "length"}


def main():
    args = parse_args()
    if os.name != "nt":
        raise SystemExit("Run this launcher with Windows python.exe; the policy server and Codex run in WSL.")
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Isaac Sim 5.1 requires the prepared Windows Python 3.11 environment.")
    if not 1 <= args.port <= 65535:
        raise SystemExit("Port must be 1..65535.")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.task):
        raise SystemExit("Task must be an official task module name.")
    root, project = args.robodojo_root.resolve(), args.project.resolve()
    if project != PROJECT:
        raise SystemExit("--project must be this isolated submission checkout.")
    if _inside(root, project) or _inside(project, root):
        raise SystemExit("Use a separate RoboDojo checkout, outside this submission repository.")
    entrypoint = root / "src/eval_client/main.py"
    task_config = root / "task/RoboDojo/config" / (args.task + ".yml")
    task_module = root / "task/RoboDojo/tasks" / (args.task + ".py")
    policy_deploy = root / "XPolicyLab/policy" / POLICY / "deploy.yml"
    for path in (entrypoint, task_config, task_module, policy_deploy, project / "src/manipisa/__init__.py"):
        if not path.is_file():
            raise SystemExit(f"Required file missing: {path}")

    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    if args.accept_eula:
        os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    if not args.check_only and os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise SystemExit("Accept the NVIDIA Omniverse EULA before launching (--accept-eula).")
    _add_no_proxy(args.host)
    # Never pip-install into the existing Windows environment.
    overlays = list(args.overlay)
    default_overlay = WORK / "sim-deps-windows"
    if default_overlay.is_dir():
        overlays.append(default_overlay)
    protocol_overlay = (args.protocol_deps or WORK / "protocol-deps").resolve()
    if args.protocol_deps is not None and not protocol_overlay.is_dir():
        raise SystemExit(f"Protocol dependency directory missing: {protocol_overlay}")
    if protocol_overlay.is_dir():
        overlays.insert(0, protocol_overlay)
    paths = [Path(__file__).resolve().parent, project, root, root / "XPolicyLab"]
    # Only the official wire protocol needs priority over Isaac Sim's older
    # websockets. Missing simulation packages fall back to the isolated overlay,
    # preserving the existing simulator's Pillow/numpy/other pinned versions.
    if protocol_overlay.is_dir():
        paths.append(protocol_overlay)
    if args.isaaclab_source is not None:
        source = args.isaaclab_source.resolve() / "source"
        if not (source / "isaaclab/isaaclab/__init__.py").is_file():
            raise SystemExit(f"Invalid IsaacLab source checkout: {source.parent}")
        paths.extend(p for p in sorted(source.iterdir()) if (p / p.name / "__init__.py").is_file())
    curobo = (args.curobo_source or root / "third_party/curobo").resolve()
    if not (curobo / "curobo/__init__.py").is_file():
        raise SystemExit(f"Invalid cuRobo source checkout: {curobo}")
    paths.append(curobo)
    for path in paths:
        if not path.is_dir():
            raise SystemExit(f"Dependency directory missing: {path}")
    # Keep benchmark utils ahead of XPolicyLab's namespaced utility package.
    ordered_paths = list(dict.fromkeys(str(path) for path in paths))
    sys.path[:0] = ordered_paths
    from manipisa_robodojo.provenance import verify_core_tree, verify_official_checkouts
    provenance = {"core": verify_core_tree(), "official": verify_official_checkouts(root)}
    package_source = WORK / "policy" / POLICY
    installed_policy = policy_deploy.parent
    for source in package_source.iterdir():
        if source.is_file() and source.suffix in (".py", ".sh", ".yml"):
            installed = installed_policy / source.name
            if not installed.is_file() or installed.read_bytes() != source.read_bytes():
                raise SystemExit(f"Installed submission policy differs: {installed}. Use a fresh registration.")
    fallback_paths = [str(path.resolve()) for path in overlays if path != protocol_overlay]
    sys.path.extend(path for path in fallback_paths if path not in sys.path)
    os.environ["PYTHONPATH"] = os.pathsep.join(ordered_paths + [os.environ.get("PYTHONPATH", "")])
    dll_handles = []
    for overlay in overlays:
        for relative in ("nvidia/cuda_runtime/bin", "nvidia/cuda_runtime/lib",
                         "nvidia/cuda_nvrtc/bin", "nvidia/cuda_nvrtc/lib"):
            directory = overlay / relative
            if directory.is_dir():
                dll_handles.append(os.add_dll_directory(str(directory.resolve())))

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S") + f"_{os.getpid()}"
    os.environ["ROBODOJO_RUN_ID"] = run_id
    os.environ["EVAL_NUM"] = "1" if args.one_episode else "native"
    label = "diagnostic-one-episode-wsl-codex" if args.one_episode else "native-repeats-wsl-codex"
    url_host = f"[{args.host}]" if ":" in args.host else args.host
    command_args = [str(entrypoint), "--task_name", args.task, "--env_cfg_type", "arx_x5",
                    "--num_envs", "1", "--enable_cameras", "--headless",
                    "--kit_args", " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --enable isaacsim.asset.gen.conveyor",
                    "--device_id", str(args.device_id), "--policy_name", POLICY,
                    "--port", str(args.port), "--host", args.host, "--protocol", "ws",
                    "--policy_server_url", f"ws://{url_host}:{args.port}",
                    "--additional_info", label, "--seed", str(args.seed)]
    if args.graphics_api == "d3d12":
        command_args[command_args.index("--kit_args") + 1] += " --/app/vulkan=false"
    if args.sync_physics_to_usd:
        command_args[command_args.index("--kit_args") + 1] += " --/physics/updateToUsd=true"
    if args.cpu_threads is not None:
        command_args[command_args.index("--kit_args") + 1] += (
            f" --/plugins/carb.tasking.plugin/threadCount={args.cpu_threads}"
            f" --/plugins/omni.tbb.globalcontrol/maxThreadCount={args.cpu_threads}")
    output = (args.output or WORK / "results" / ("windows-sim-" + run_id)).resolve()
    if _inside(output, PROJECT):
        raise SystemExit("Use a new output directory outside the source package.")
    output.mkdir(parents=True, exist_ok=False)
    command_args[command_args.index("--kit_args") + 1] += (
        f" --portable-root {(output / 'kit-runtime').as_posix()}"
        f" --/app/settings/persistent=false --/log/file={(output / 'isaacsim.log').as_posix()}")
    os.environ["NUMBA_CACHE_DIR"] = str(output / "numba-cache")
    os.environ["CUDA_CACHE_PATH"] = str(output / "cuda-cache")
    os.environ["WARP_CACHE_PATH"] = str(output / "warp-cache")
    if args.trace_execution:
        os.environ['MANIPISA_EXECUTION_TRACE'] = str(output / 'execution-trace.jsonl')
    else:
        os.environ.pop('MANIPISA_EXECUTION_TRACE', None)

    modules = ("numpy", "scipy", "PIL", "yaml", "cv2", "msgpack", "msgpack_numpy", "websockets",
               "transforms3d", "open3d", "yourdfpy", "quaternion", "cuda", "warp",
               "curobo", "isaaclab", "isaacsim", "omegaconf")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    assets = root / "Assets"
    asset_status = {relative: (assets / relative).exists() for relative in (
        "Robots/x5", "Robots/x5/curobo.yml", "Robots/x5/X5A.urdf", "Robots/x5/ARX.usd",
        "Room/Simple_Room_nolight", "Material", "Object/RoboDojo/Geometry/camera_stand",
        "Object/RoboDojo/Rigid/bowl", f"Eval_Layout/RoboDojo/arx_x5/{args.seed}")}
    blockers = ["Missing Python modules: " + ", ".join(missing)] if missing else []
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        blockers.append("FFmpeg is missing from PATH; the official evaluator requires it for camera videos.")
    if not assets.is_dir():
        blockers.append("Official Assets directory is missing; download official scene assets first.")
    elif args.task == "stack_bowls":
        absent = [path for path, present in asset_status.items() if not present]
        if absent:
            blockers.append("Missing stack_bowls asset files/directories: " + ", ".join(absent))
        if not asset_status["Robots/x5/curobo.yml"]:
            blockers.append("Run utils/update_embodiment_config_path.py with Windows Python from the official checkout to generate robot paths.")
    windows_monitor_evidence = None
    if "yaml" not in missing:
        import yaml
        with task_config.open(encoding="utf-8") as stream:
            task_cfg = yaml.safe_load(stream) or {}
        if task_cfg.get("Articulation"):
            if not args.windows_physx_monitor:
                blockers.append("This task uses the official Linux-only fcntl PhysX monitor; Windows support is not implemented.")
            else:
                try:
                    if args.windows_physx_capture is None:
                        raise RuntimeError('Windows PhysX monitoring requires --windows-physx-capture; the old pipe adapter is not validated')
                    from manipisa_robodojo.windows_physx_file_monitor import install
                    windows_monitor_evidence = install(root, output / 'physx-monitor',
                        capture_path=args.windows_physx_capture, kit_log_path=output/'isaacsim.log',
                        report_path=output / 'windows-physx-monitor.json')
                except (OSError, RuntimeError) as exc:
                    blockers.append(f"Windows PhysX monitor setup failed: {exc}")
        with policy_deploy.open(encoding="utf-8") as stream:
            deploy_cfg = yaml.safe_load(stream) or {}
        if deploy_cfg.get("eval_batch", False):
            blockers.append("This adapter requires eval_batch=false in its added deploy.yml.")
        from manipisa_robodojo.x5_collision import X5CollisionModel
        try:
            with (assets / 'Robots/x5/curobo.yml').open(encoding='utf-8') as stream:
                X5CollisionModel(yaml.safe_load(stream)['robot_cfg']['kinematics'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            blockers.append(f'Official X5 collision configuration validation failed: {exc}')
    imported = {}
    if args.check_imports and not missing:
        from manipisa_robodojo.source_version import load_curobo
        try:
            imported["curobo_source"] = load_curobo(curobo)
        except Exception as exc:
            blockers.append(f"cuRobo source preparation failed: {type(exc).__name__}: {exc}")
        for module_name in ("omegaconf", "transforms3d", "open3d", "yourdfpy", "quaternion",
                            "cuda.core", "warp", "curobo", "curobo.inverse_kinematics"):
            try:
                module = importlib.import_module(module_name)
                imported[module_name] = {"file": getattr(module, "__file__", None),
                                         "version": getattr(module, "__version__", None)}
            except Exception as exc:
                imported[module_name] = {"error": f"{type(exc).__name__}: {exc}"}
                blockers.append(f"Import failed: {module_name}: {type(exc).__name__}: {exc}")
    manifest = {"python": sys.executable, "process_id": os.getpid(), "platform": sys.platform, "official_entrypoint": str(entrypoint),
                "argv": command_args, "working_directory": str(root), "sys_path_additions": ordered_paths,
                "fallback_dependency_paths": fallback_paths,
                "provenance": provenance,
                "mode": "diagnostic_one_episode" if args.one_episode else "native_repeats_for_one_task",
                "EVAL_NUM": os.environ["EVAL_NUM"], "official_score": None,
                "transport_override": None,
                "transport_parameters": "unmodified official PolicyEvalClientConfig defaults",
                "graphics_api": args.graphics_api,
                "graphics_compatibility_override": ("--/app/vulkan=false" if args.graphics_api == "d3d12" else None),
                "physics_transform_output_override": ("--/physics/updateToUsd=true" if args.sync_physics_to_usd else None),
                "kit_worker_threads_override": args.cpu_threads,
                "windows_physx_monitor": windows_monitor_evidence,
                "execution_trace": os.environ.get('MANIPISA_EXECUTION_TRACE'),
                "x5_collision_calibration": None,
                "collision_model": "official_unmodified",
                "asset_path_presence_only": asset_status, "missing_modules": missing,
                "dependency_imports": imported,
                "ffmpeg_executable": ffmpeg, "cuda_path": os.environ.get("CUDA_PATH"),
                "memory_at_preflight_bytes": _memory_status(),
                "kit_portable_root": str(output / "kit-runtime"),
                "blockers": blockers, "check_only": args.check_only}
    (output / "launcher-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if blockers:
        raise SystemExit("Preflight blocked; see launcher-manifest.json. No simulator was launched.")
    if args.check_only:
        print("Preflight completed. Asset presence and import lookup do not validate CUDA or physics.", flush=True)
        return

    from manipisa_robodojo.source_version import load_curobo
    source_version = load_curobo(curobo)
    (output / "curobo-source.json").write_text(json.dumps(source_version, indent=2), encoding="utf-8")
    os.chdir(root)
    sys.argv = command_args
    if windows_monitor_evidence is not None:
        from manipisa_robodojo.windows_physx_file_monitor import install_kit_startup_check
        install_kit_startup_check()
    print(f"Launching official RoboDojo evaluator ({label}); scores will be under {root / 'eval_result'}", flush=True)
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
