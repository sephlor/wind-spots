import json

from evals.agent.trajectory import StopReason, Trajectory


def make() -> Trajectory:
    return Trajectory(task_id="t1", task={"id": "t1"}, model="fake", system_prompt="sys")


def test_steps_keep_their_order_and_shape():
    trajectory = make()
    trajectory.add_user("is crissy on?")
    trajectory.add_model(None, [{"id": "call_0", "name": "get_wind_forecast", "args": {"spots": ["Crissy Field"]}}], {"input_tokens": 10, "output_tokens": 2})
    trajectory.add_tool_result("call_0", "get_wind_forecast", False, {"forecasts": []}, 5)
    trajectory.add_model("Yes, 18 knots.", [], {"input_tokens": 20, "output_tokens": 6})

    assert [step["type"] for step in trajectory.steps] == ["user", "model", "tool_result", "model"]
    assert trajectory.tool_calls == [{"id": "call_0", "name": "get_wind_forecast", "args": {"spots": ["Crissy Field"]}}]


def test_usage_sums_every_model_step():
    trajectory = make()
    trajectory.add_model(None, [], {"input_tokens": 10, "output_tokens": 2})
    trajectory.add_model("done", [], {"input_tokens": 20, "output_tokens": None})

    assert trajectory.usage == {"input_tokens": 30, "output_tokens": 2}


def test_to_json_is_one_line_with_plain_values():
    trajectory = make()
    trajectory.add_user("hi")
    trajectory.final_answer = "hello"
    trajectory.stop_reason = StopReason.FINAL_ANSWER

    line = trajectory.to_json()
    record = json.loads(line)

    assert "\n" not in line
    assert record["stop_reason"] == "final_answer"
    assert record["usage"] == {"input_tokens": 0, "output_tokens": 0}
    assert record["steps"] == [{"type": "user", "text": "hi", "simulated": False}]


def test_waiting_separates_time_spent_asleep_from_time_spent_working():
    trajectory = make()
    trajectory.add_model(None, [], {"input_tokens": 1, "output_tokens": 1},
                         {"duration_ms": 25000, "attempts": 2, "waited_ms": 21000})
    trajectory.add_model("done", [], {"input_tokens": 1, "output_tokens": 1},
                         {"duration_ms": 3000, "attempts": 1, "waited_ms": 0})

    assert trajectory.waiting == {"model_ms": 28000, "waited_ms": 21000, "retries": 1}
    assert trajectory.to_dict()["waiting"]["waited_ms"] == 21000


def test_a_model_step_without_timing_still_records_one():
    trajectory = make()
    trajectory.add_model("hi", [], {"input_tokens": 1, "output_tokens": 1})

    assert trajectory.steps[0]["attempts"] == 1
    assert trajectory.waiting == {"model_ms": 0, "waited_ms": 0, "retries": 0}
