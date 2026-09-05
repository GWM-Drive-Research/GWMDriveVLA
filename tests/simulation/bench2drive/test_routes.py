from __future__ import annotations

from pathlib import Path

import pytest

from cwmdrivevla.simulation.bench2drive.runtime.routes import (
    official_route_result_id,
    parse_routes,
)
from cwmdrivevla.simulation.bench2drive.runtime.scenario import load_scenario_annotations


def test_parse_routes_preserves_bench2drive_waypoints_scenarios_and_weather(tmp_path):
    source = tmp_path / "routes.xml"
    source.write_text(
        """\
<routes>
  <route id="1711" town="Town12">
    <waypoints>
      <position x="1.0" y="2.0" z="3.0" />
      <position x="4.0" y="5.0" z="6.0" />
    </waypoints>
    <scenarios>
      <scenario name="ParkingCutIn_1" type="ParkingCutIn">
        <direction value="left" />
        <trigger_point x="4.0" y="5.0" z="6.0" yaw="-90.2" />
      </scenario>
    </scenarios>
    <weathers>
      <weather route_percentage="0" cloudiness="100" wetness="80" />
      <weather route_percentage="100" cloudiness="20" wetness="10" />
    </weathers>
  </route>
</routes>
""",
        encoding="utf-8",
    )

    routes = parse_routes(source)

    assert len(routes) == 1
    route = routes[0]
    assert (route.route_id, route.town) == ("1711", "Town12")
    assert [(point.x, point.y, point.z) for point in route.waypoints] == [
        (1.0, 2.0, 3.0),
        (4.0, 5.0, 6.0),
    ]
    assert route.scenarios[0].name == "ParkingCutIn_1"
    assert route.scenarios[0].scenario_type == "ParkingCutIn"
    assert route.scenarios[0].parameters["direction"] == {"value": "left"}
    assert route.scenarios[0].trigger_point["yaw"] == -90.2
    assert route.weathers[1].route_percentage == 100.0
    assert route.weathers[1].attributes["cloudiness"] == 20.0


def test_parse_routes_supports_explicit_route_subset_and_rejects_duplicates(tmp_path):
    source = tmp_path / "routes.xml"
    source.write_text(
        "<routes><route id='1' town='Town01'><waypoints><position x='0' y='0' z='0'/></waypoints></route>"
        "<route id='2' town='Town02'><waypoints><position x='1' y='1' z='1'/></waypoints></route></routes>",
        encoding="utf-8",
    )

    assert [route.route_id for route in parse_routes(source, route_ids={"2"})] == ["2"]

    source.write_text(
        "<routes><route id='1' town='Town01'/><route id='1' town='Town02'/></routes>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate route id"):
        parse_routes(source)


def test_official_route_result_id_matches_bench2drive_leaderboard():
    assert official_route_result_id("1711") == "RouteScenario_1711_rep0"
    assert official_route_result_id("1711", repetition=2) == "RouteScenario_1711_rep2"


def test_load_scenario_annotations_normalizes_town_mapping(tmp_path):
    path = tmp_path / "scenarios.json"
    path.write_text(
        '{"available_scenarios": [{"Town01": [{"scenario_type": "Scenario1", '
        '"available_event_configurations": [{"transform": {"x": "1"}}]}]}]}',
        encoding="utf-8",
    )

    annotations = load_scenario_annotations(path)

    assert tuple(annotations) == ("Town01",)
    assert annotations["Town01"][0]["scenario_type"] == "Scenario1"


def test_load_scenario_annotations_rejects_malformed_document(tmp_path):
    path = Path(tmp_path) / "bad.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="available_scenarios"):
        load_scenario_annotations(path)
