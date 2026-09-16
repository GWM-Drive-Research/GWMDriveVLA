"""Framework-owned Bench2Drive route execution built on bundled MIT runtime code."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import copy
from importlib.util import find_spec
import math
from pathlib import Path
import sys
import traceback
from typing import Any

from .agent import FrameworkAgent
from .routes import RouteDefinition, official_route_result_id
from .statistics import TrafficEvent, compute_route_statistics
from .vendor import activate_bundled_runtime


TRAFFIC_SIGN_SCENARIOS = frozenset(
    {
        "BlockedIntersection",
        "OppositeVehicleTakingPriority",
        "OppositeVehicleRunningRedLight",
        "PedestrianCrossing",
        "VehicleTurningRoute",
        "VehicleTurningRoutePedestrian",
        "EnterActorFlow",
        "CrossingBicycleFlow",
        "NonSignalizedJunctionLeftTurn",
        "NonSignalizedJunctionRightTurn",
        "NonSignalizedJunctionLeftTurnEnterFlow",
        "SignalizedJunctionLeftTurn",
        "SignalizedJunctionRightTurn",
        "SignalizedJunctionLeftTurnEnterFlow",
        "T_Junction",
        "VanillaNonSignalizedTurn",
        "VanillaSignalizedTurnEncounterGreenLight",
        "VanillaSignalizedTurnEncounterRedLight",
        "VanillaNonSignalizedTurnEncounterStopsign",
    }
)


def junction_completion(interpolated_route: Sequence[Any], carla_map: Any) -> float:
    """Compute the official traffic-sign completion threshold."""

    if not interpolated_route:
        raise ValueError("interpolated Bench2Drive route is empty")
    for count, item in enumerate(interpolated_route, start=1):
        transform = item[0]
        waypoint = carla_map.get_waypoint(transform.location)
        if waypoint.is_junction:
            return float(count + 8) / float(len(interpolated_route))
    raise RuntimeError("Bench2Drive traffic-sign route does not contain a junction")


def route_metadata(config: Any, interpolated_route: Sequence[Any], carla_map: Any) -> dict[str, Any]:
    scenarios = getattr(config, "scenario_configs", ())
    if not scenarios:
        raise ValueError("Bench2Drive route config contains no embedded scenario")
    scenario_type = str(scenarios[0].type)
    metadata: dict[str, Any] = {"scenario_type": scenario_type}
    if scenario_type in TRAFFIC_SIGN_SCENARIOS:
        metadata["junction_completion"] = junction_completion(
            interpolated_route, carla_map
        )
    return metadata


def _activate_carla_python_api(carla_root: Path) -> None:
    python_api = carla_root / "PythonAPI" / "carla"
    if python_api.is_dir() and str(python_api) not in sys.path:
        sys.path.insert(0, str(python_api))

    # Prefer an environment-installed CARLA wheel.  The binary distribution
    # shipped inside a CARLA archive is tied to the Python minor version in its
    # filename and must not shadow (for example) a working cp310 wheel with the
    # archive's legacy py3.7 egg.  PythonAPI/carla is still added above because
    # it provides the separate top-level ``agents`` package.
    if "carla" in sys.modules or find_spec("carla") is not None:
        return

    distributions = carla_root / "PythonAPI" / "carla" / "dist"
    if distributions.is_dir():
        eggs = sorted(distributions.glob("carla-0.9.15-*.egg"))
        version_markers = {
            f"py{sys.version_info.major}.{sys.version_info.minor}",
            f"cp{sys.version_info.major}{sys.version_info.minor}",
        }
        compatible = [
            egg for egg in eggs if any(marker in egg.name for marker in version_markers)
        ]
        if compatible:
            sys.path.insert(0, str(compatible[0]))
            return
        if eggs:
            available = ", ".join(egg.name for egg in eggs)
            raise RuntimeError(
                "CARLA_ROOT only contains Python-incompatible CARLA distributions "
                f"({available}); install carla==0.9.15 into this environment"
            )
    raise ImportError(
        "CARLA 0.9.15 Python API is unavailable; install carla==0.9.15 into "
        "the evaluation environment"
    )


def _events(scenario: Any) -> list[TrafficEvent]:
    values: list[TrafficEvent] = []
    for criterion in scenario.get_criteria():
        for event in criterion.events:
            event_type = str(event.get_type()).rsplit(".", 1)[-1]
            values.append(
                TrafficEvent(
                    event_type=event_type,
                    message=str(event.get_message()),
                    data=event.get_dict(),
                )
            )
    return values


def _route_length(route: Sequence[Any]) -> float:
    result = 0.0
    previous = None
    for transform, _option in route:
        location = transform.location
        if previous is not None:
            if hasattr(location, "distance"):
                result += float(location.distance(previous))
            else:
                result += math.sqrt(
                    (float(location.x) - float(previous.x)) ** 2
                    + (float(location.y) - float(previous.y)) ** 2
                    + (float(location.z) - float(previous.z)) ** 2
                )
        previous = location
    return result


def _world_settings(carla: Any, *, synchronous: bool) -> Any:
    values = dict(
        synchronous_mode=synchronous,
        deterministic_ragdolls=synchronous,
        spectator_as_ego=not synchronous,
    )
    if synchronous:
        values["fixed_delta_seconds"] = 0.05
    return carla.WorldSettings(**values)


def _initialize_traffic_manager(client: Any, carla: Any, tm_port: int):
    """Match Bench2Drive's initial synchronous-world-before-TM ordering.

    Route loading uses reset_settings=False, so configure the initial world
    before creating a synchronous traffic manager or loading a route town.
    """
    client.get_world().apply_settings(_world_settings(carla, synchronous=True))
    traffic_manager = client.get_trafficmanager(int(tm_port))
    traffic_manager.set_synchronous_mode(True)
    traffic_manager.set_hybrid_physics_mode(True)
    return traffic_manager


def _load_world(client: Any, carla: Any, data_provider: Any, traffic_manager: Any, town: str, tm_port: int, seed: int):
    print(f"[bench2drive] world phase=load town={town} tm={tm_port}", flush=True)
    world = client.load_world(town, reset_settings=False)
    print(f"[bench2drive] world phase=settings town={town} tm={tm_port}", flush=True)
    world.apply_settings(_world_settings(carla, synchronous=True))
    settings = world.get_settings()
    settings.tile_stream_distance = 650
    settings.actor_active_distance = 650
    world.apply_settings(settings)
    world.reset_all_traffic_lights()
    print(f"[bench2drive] world phase=provider town={town} tm={tm_port}", flush=True)
    data_provider.set_client(client)
    data_provider.set_traffic_manager_port(tm_port)
    data_provider.set_world(world)
    print(f"[bench2drive] world phase=traffic_seed town={town} tm={tm_port}", flush=True)
    traffic_manager.set_random_device_seed(seed)
    print(f"[bench2drive] world phase=first_tick town={town} tm={tm_port}", flush=True)
    world.tick()
    map_name = data_provider.get_map().name.split("/")[-1]
    if map_name != town:
        raise RuntimeError(f"CARLA loaded {map_name}, Bench2Drive route requires {town}")
    print(f"[bench2drive] world phase=ready town={town} tm={tm_port}", flush=True)
    return world


def _cleanup_steps(steps, *, preserve_error: bool) -> None:
    """Attempt every cleanup without replacing an active execution error."""
    first_error = None
    for cleanup in steps:
        try:
            cleanup()
        except Exception as exc:
            if first_error is None:
                first_error = exc
            if preserve_error:
                traceback.print_exc()
    if not preserve_error and first_error is not None:
        raise first_error


def _report_execution_error(reporter, error: BaseException) -> None:
    """Notify the supervisor before native cleanup can obscure a model error."""
    if reporter is None or isinstance(error, GeneratorExit):
        return
    try:
        reporter(error)
    except BaseException:
        # Reporting is advisory to error ordering, never permission to replace
        # the original exception when the parent/pipe is already unavailable.
        pass


def _shutdown_simulation(client: Any, carla: Any, traffic_manager: Any, *, preserve_error: bool) -> None:
    """Join this worker's native TM before its owned CARLA server is stopped.

    Switching the TM to asynchronous mode does not stop its C++ polling
    thread. Leaving that thread alive while OwnedCarlaProcess stops the
    server can abort the entire Python worker on an uncaught RPC timeout.
    The public CARLA 0.9.15 shut_down API removes this TM from its native
    registry and joins its worker thread while the server is still alive.
    """
    steps = [lambda: client.set_timeout(10.0), traffic_manager.shut_down]
    if not preserve_error:
        steps.append(lambda: client.get_world().apply_settings(
            _world_settings(carla, synchronous=False)))
    _cleanup_steps(steps, preserve_error=preserve_error)


def _run_one(
    *,
    config: Any,
    policy: Any,
    client: Any,
    carla: Any,
    data_provider: Any,
    route_scenario_type: Any,
    scenario_manager_type: Any,
    sensor_interface_type: Any,
    game_time: Any,
    traffic_manager: Any,
    traffic_manager_port: int,
    timeout: float,
    seed: int,
    debug: int,
    tick_runtime_error_type: type[Exception] | None = None,
    _error_reporter: Callable[[BaseException], None] | None = None,
) -> tuple[Any, Mapping[str, Any], Mapping[str, Any]]:
    result_id = official_route_result_id(
        config.name.removeprefix("RouteScenario_"),
        repetition=int(config.repetition_index),
    )
    world = _load_world(
        client,
        carla,
        data_provider,
        traffic_manager,
        str(config.town),
        traffic_manager_port,
        seed,
    )
    route_scenario = None
    manager = scenario_manager_type(timeout, None, debug)
    agent = FrameworkAgent(
        policy,
        route_id=result_id,
        sensor_interface=sensor_interface_type(),
        game_time=game_time,
        carla_module=carla,
    )
    failure_message = ""
    try:
        route_scenario = route_scenario_type(
            world=world, config=config, debug_mode=debug
        )
        agent.hero_actor = route_scenario.ego_vehicles[0]
        agent.set_global_plan(route_scenario.gps_route, route_scenario.route)
        manager.load_scenario(
            route_scenario,
            agent,
            int(config.index),
            int(config.repetition_index),
        )
        manager.tick_count = 0
        try:
            manager.run_scenario()
        except BaseException as exc:
            if tick_runtime_error_type is None or not isinstance(exc, tick_runtime_error_type):
                _report_execution_error(_error_reporter, exc)
                raise
            # The official 4000-tick driving budget is a route outcome, not
            # permission to turn arbitrary model/CUDA errors into results.
            failure_message = f"{type(exc).__name__}: {exc}"
        finally:
            primary_error = sys.exc_info()[0] is not None
            stop_steps = []
            if primary_error:
                stop_steps += [lambda: client.set_timeout(10.0),
                               lambda: setattr(manager, '_running', False)]
            stop_steps.append(manager.stop_scenario)
            _cleanup_steps(stop_steps, preserve_error=primary_error)
        metadata = route_metadata(config, route_scenario.route, world.get_map())
        statistics = compute_route_statistics(
            route_id=result_id,
            events=_events(route_scenario),
            route_length=_route_length(route_scenario.route),
            duration_game=manager.scenario_duration_game,
            duration_system=manager.scenario_duration_system,
            failure_message=failure_message,
            route_timed_out=bool(route_scenario.timeout_node.timeout),
        )
        return statistics, agent.telemetry, metadata
    except BaseException as exc:
        # Includes errors in load_scenario, metadata and statistics as well as
        # run_scenario. Report before manager/actor/provider cleanup starts.
        _report_execution_error(_error_reporter, exc)
        raise
    finally:
        primary_error = sys.exc_info()[0] is not None
        cleanup_steps = [manager.cleanup]
        if primary_error:
            cleanup_steps.insert(0, lambda: client.set_timeout(10.0))
        if route_scenario is not None:
            cleanup_steps.append(route_scenario.remove_all_actors)
        cleanup_steps.append(data_provider.cleanup)
        _cleanup_steps(cleanup_steps, preserve_error=primary_error)


def _parsed_in_requested_order(parsed: Sequence[Any], routes: Sequence[RouteDefinition]):
    """The bundled XML parser returns XML order, not the requested shard order."""
    requested = [str(route.route_id) for route in routes]
    names = [str(config.name).removeprefix("RouteScenario_") for config in parsed]
    if len(set(names)) != len(names) or len(set(requested)) != len(requested):
        raise ValueError("duplicate route IDs in parsed or requested routes")
    if set(names) != set(requested):
        raise ValueError("parsed route coverage differs from the requested worker shard")
    by_id = dict(zip(names, parsed, strict=True))
    return [by_id[route_id] for route_id in requested]


def run_routes(
    *,
    routes: Sequence[RouteDefinition],
    routes_path: str | Path,
    policy: Any,
    host: str,
    rpc_port: int,
    traffic_manager_port: int,
    config: Mapping[str, Any],
    repetitions: int = 1,
    first_repetition: int = 0,
    route_index_offset: int = 0,
    server_is_alive: Callable[[], bool] | None = None,
    _error_reporter: Callable[[BaseException], None] | None = None,
) -> Iterator[tuple[Any, Mapping[str, Any], Mapping[str, Any]]]:
    """Yield each completed route before starting another or changing maps."""

    simulator = config.get("SIMULATOR", {})
    closed_loop = config.get("CLOSED_LOOP", {})
    carla_root = Path(str(simulator.get("ROOT", ""))).expanduser().resolve()
    _activate_carla_python_api(carla_root)
    activate_bundled_runtime()

    import carla
    from leaderboard.envs.sensor_interface import SensorInterface
    from leaderboard.scenarios.route_scenario import RouteScenario
    from leaderboard.scenarios.scenario_manager import ScenarioManager, TickRuntimeError
    from leaderboard.utils.route_parser import RouteParser
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime

    client = carla.Client(str(host), int(rpc_port))
    timeout = float(closed_loop.get("ROUTE_TIMEOUT_SECONDS", 600.0))
    client.set_timeout(timeout)
    traffic_manager = _initialize_traffic_manager(client, carla, traffic_manager_port)
    seed = int(closed_loop.get("TRAFFIC_MANAGER_SEED", 0))
    debug = int(closed_loop.get("DEBUG", 0))
    failed = False
    try:
        subset = ",".join(route.route_id for route in routes)
        parsed = _parsed_in_requested_order(
            RouteParser.parse_routes_file(str(routes_path), subset), routes
        )
        index = int(route_index_offset)
        for route_number, route_config in enumerate(parsed):
            start = int(first_repetition) if route_number == 0 else 0
            for repetition in range(start, int(repetitions)):
                current = copy.copy(route_config)
                current.index = index
                current.repetition_index = repetition
                print(f"[bench2drive] starting {current.name} repetition={repetition} rpc={rpc_port}", flush=True)
                outcome = _run_one(
                        config=current,
                        policy=policy,
                        client=client,
                        carla=carla,
                        data_provider=CarlaDataProvider,
                        route_scenario_type=RouteScenario,
                        scenario_manager_type=ScenarioManager,
                        sensor_interface_type=SensorInterface,
                        game_time=GameTime,
                        traffic_manager=traffic_manager,
                        traffic_manager_port=int(traffic_manager_port),
                        timeout=timeout,
                        seed=seed,
                        debug=debug,
                        tick_runtime_error_type=TickRuntimeError,
                        _error_reporter=_error_reporter,
                )
                if server_is_alive is not None and not server_is_alive():
                    raise RuntimeError(f"CARLA exited while running {current.name}")
                print(f"[bench2drive] finished {current.name}: {outcome[0].status}", flush=True)
                yield outcome
                index += 1
    except BaseException as exc:
        failed = True
        # Covers stream/parser/world errors before the final native TM shutdown.
        _report_execution_error(_error_reporter, exc)
        raise
    finally:
        # Close the native TM on success, failure and generator cancellation.
        # Preserve execution errors and avoid a world-reset RPC after failure.
        _shutdown_simulation(client, carla, traffic_manager, preserve_error=failed)


__all__ = ["junction_completion", "route_metadata", "run_routes"]
