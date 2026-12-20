"""Build the experiment report from saved training and evaluation artifacts."""

import csv
import json
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from run_experiments import EXPERIMENTS, ROOT


REWARD_TAG = "Training/mean_reward"
COMPARISON_RUNS = {"baseline", "scale_500", "box_target_strong", "qpos_strong"}


def load_run(experiment):
    directory = ROOT / "logs" / experiment["name"]
    evaluation = directory / "evaluation.json"
    if not evaluation.is_file():
        return None
    result = json.loads(evaluation.read_text(encoding="utf-8"))
    episodes = result["episodes"]
    if len(episodes) != 10 or len({episode["seed"] for episode in episodes}) != 10:
        raise ValueError(f"Expected 10 separate episodes: {evaluation}")
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    curve = events.Scalars(REWARD_TAG)
    if not curve or curve[-1].step != experiment["final_iteration"]:
        raise ValueError(f"Missing the final training scalar: {directory}")
    environment = json.loads((directory / "environment.json").read_text())
    return {
        "device": environment["device"],
        "num_envs": environment["num_envs"],
        "reward": curve[-1].value,
        "success": sum(episode["success"] for episode in episodes),
        "grasps": sum(episode["grasp"] for episode in episodes),
        "distance": median(episode["distance_m"] for episode in episodes),
        "closest": median(episode["closest_gripper_m"] for episode in episodes),
        "seconds": json.loads((directory / "timing.json").read_text())["training_seconds"],
        "curve": curve,
    }


def write_chart(results):
    if not results:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (scale_axis, axis) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for name, run in results.items():
        steps = [point.step for point in run["curve"]]
        rewards = [point.value for point in run["curve"]]
        line, = axis.plot(steps, rewards, label=name, linewidth=1.2)
        if name in {"baseline", "scale_500"}:
            scale_axis.plot(steps, rewards, label=name, color=line.get_color(), linewidth=1.2)
    axis.set_title("Все прогоны")
    scale_axis.set_title("Baseline и изменение масштаба")
    for panel in (scale_axis, axis):
        panel.set(xlabel="Итерация PPO", ylabel=REWARD_TAG)
        panel.grid(alpha=0.25)
        if panel.lines:
            panel.legend()
    fig.savefig(ROOT / "learning_curves.png", dpi=160)
    plt.close(fig)


def describe_baseline(baseline):
    curve = baseline["curve"]
    early = median(point.value for point in curve[:50])
    before_last = median(point.value for point in curve[-100:-50])
    late = median(point.value for point in curve[-50:])
    delta = late - before_last
    if abs(delta) < max(1.0, abs(before_last) * 0.05):
        shape = "В конце кривая приблизилась к плато"
    else:
        shape = "В конце награда продолжила расти" if delta > 0 else "В конце награда снизилась"
    return (f"Медиана первых 50 точек TensorBoard составила {early:.2f}, "
            f"а последних 50 — {late:.2f}. {shape} "
            f"(разница медиан двух последних окон по 50 точек составила {delta:+.2f}).")


def compare_known(results):
    baseline = results["baseline"]
    scale = results["scale_500"]
    box = results["box_target_strong"]
    qpos = results["qpos_strong"]
    alternatives = {name: abs(results[name]["success"] - baseline["success"])
                    for name in ("scale_500", "box_target_strong", "qpos_strong")}
    largest_delta = max(alternatives.values())
    strongest = ", ".join(f"`{name}`" for name, delta in alternatives.items() if delta == largest_delta)
    sr_summary = (f"Наибольшее отклонение от baseline по SR зафиксировано у {strongest}. "
                  if largest_delta else "На выбранных десяти эпизодах SR у всех четырёх запусков одинаков. ")
    scale_reward = scale["reward"] - baseline["reward"]
    scale_sr = (scale["success"] - baseline["success"]) * 10
    reward_name = max(alternatives, key=lambda name: abs(results[name]["reward"] - baseline["reward"]))
    reward_delta = results[reward_name]["reward"] - baseline["reward"]
    return (sr_summary +
            f"Сокращение числа итераций изменило `mean_reward` на {scale_reward:+.2f}, "
            f"а SR на {scale_sr:+d} п. п. "
            f"При усилении `box_target` получено {box['success']}/10 успехов, "
            f"при усилении `robot_target_qpos` — {qpos['success']}/10. "
            "После изменения весов `mean_reward` измеряет уже другую функцию награды, "
            "поэтому качество выполнения задачи сравнивается по SR с единым критерием успеха. "
            f"Наибольший сдвиг `mean_reward` получен у `{reward_name}` ({reward_delta:+.2f}).")


def test_hypothesis(baseline, experiment):
    reward_delta = experiment["reward"] - baseline["reward"]
    sr_delta = experiment["success"] - baseline["success"]
    reward_outcome = "подтвердился" if reward_delta > 0 else "не подтвердился"
    sr_outcome = "подтвердился" if abs(sr_delta) <= 1 else "не подтвердился"
    interpretation = ("При тех же десяти начальных состояниях роста успешности не наблюдалось."
                      if sr_delta == 0 else "Одного прогона недостаточно для оценки устойчивости разницы в SR.")
    return (f"После увеличения `no_floor_collision` до `2.5` `mean_reward` изменился на "
            f"{reward_delta:+.2f}, а SR — на {sr_delta * 10:+d} п. п. "
            f"Прогноз роста `mean_reward` {reward_outcome}, прогноз близкого к baseline SR "
            f"{sr_outcome}. Веса награды меняют вклад избегания контакта с полом, "
            "а SR измеряет только доставку куба. " + interpretation)


def main():
    results = {}
    for experiment in EXPERIMENTS:
        run = load_run(experiment)
        if run is not None:
            results[experiment["name"]] = run
    baseline = results.get("baseline")
    columns = ["Эксперимент", "Изменение", "Команда", "mean_reward", "Δ mean_reward",
               "SR", "Δ SR, п. п.", "Время, с", "Захваты", "Поведение на инференсе"]
    rows = []
    for experiment in EXPERIMENTS:
        name = experiment["name"]
        command = " ".join(["python3 train.py --exp_name", name, *experiment["args"]])
        run = results.get(name)
        if run is None:
            rows.append([name, experiment["change"], command, *(["—"] * 6), "Оценка ожидается"])
            continue
        delta_reward = "—" if baseline is None else f"{run['reward'] - baseline['reward']:+.2f}"
        delta_sr = "—" if baseline is None else f"{(run['success'] - baseline['success']) * 10:+d}"
        behavior = (f"Минимальная дистанция гриппер–куб (медиана по эпизодам) {run['closest']:.3f} м, "
                    f"финальная дистанция куб–цель {run['distance']:.3f} м (медиана)")
        rows.append([name, experiment["change"], command, f"{run['reward']:.2f}", delta_reward,
                     f"{run['success']}/10", delta_sr, f"{run['seconds']:.1f}",
                     f"{run['grasps']}/10", behavior])
    with (ROOT / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([columns, *rows])

    document = ["# Практика 2 — эксперименты с обучением PandaPickCube", "",
                f"Обучение и оценка завершены для {len(results)} из {len(EXPERIMENTS)} запусков.", "",
                f"`mean_reward` — последняя точка `{REWARD_TAG}` в TensorBoard. SR — доля из 10 "
                "эпизодов на одной тестовой конфигурации среды (семена 42–51), где в конце куб "
                "оказался ближе 0,05 м к цели. Захват засчитан при высоте куба выше 0,2 м. "
                "Время измерено вокруг вызова обучения и включает компиляцию JAX при первом обращении. "
                "Часть запусков выполнялась параллельно на одном CPU, поэтому время зависит от нагрузки.",
                "", "## Таблица наблюдений", "", "| " + " | ".join(columns) + " |",
                "| " + " | ".join(["---"] * len(columns)) + " |"]
    document.extend("| " + " | ".join(row) + " |" for row in rows)
    if baseline:
        document.extend(["", "## Baseline", "",
                         f"Обучение на `{baseline['device']}` с {baseline['num_envs']} параллельными средами. "
                         f"Успешных доставок куба на инференсе — {baseline['success']} из 10.",
                         "", describe_baseline(baseline)])
    if results:
        document.extend(["", "![Кривые обучения](learning_curves.png)"])
    if COMPARISON_RUNS <= results.keys():
        document.extend(["", "## Сравнение четырёх запусков", "", compare_known(results)])
    if baseline and "floor_collision_2_5" in results:
        document.extend(["", "## Самостоятельный эксперимент", "", "[Гипотеза](Гипотеза.md)", "",
                         test_hypothesis(baseline, results["floor_collision_2_5"])])
    write_chart(results)
    (ROOT / "Отчёт.md").write_text("\n".join(document) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
