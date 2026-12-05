import json

from ranplan.overlap import closeness


def row(sites, forbidden=(), caps=None, masts=3, extra="demand 1"):
    scenario = {"sites": list(sites), "forbidden_sites": list(forbidden), "power_caps": caps or {}, "max_masts": masts}
    lines = ["Radio plan", "Limits", *(f"site {site}" for site in sites), f"protected {sorted(forbidden)}", extra]
    return {"prompt": "\n".join(lines), "scenario": scenario}


def test_repeated_prompts_site_sets_and_tasks_are_counted_apart():
    train = [row([1, 2, 3], forbidden=[1]), row([4, 5, 6]), row([7, 8, 9, 10])]
    evals = [
        row([1, 2, 3], forbidden=[1]),  # the same prompt
        row([1, 2, 3], forbidden=[2]),  # the same sites, another restriction
        row([4, 5, 6], extra="demand 2"),  # the same task, another demand
        row([11, 12, 13], extra="demand 3"),  # nothing in common
    ]
    report = closeness(evals, train)
    assert report["same_prompt"] == 1
    assert report["same_site_set"] == 3
    assert report["same_sites_restrictions_and_mast_limit"] == 2
    assert report["nearest_site_set_jaccard"]["max"] == 1.0
    assert json.dumps(report)


def test_template_lines_do_not_count_as_shared():
    train = [row([1, 2, 3]), row([4, 5, 6]), row([7, 8, 9])]
    report = closeness([row([10, 11, 12], extra="demand 9")], train)
    # "Radio plan", "Limits", and the restriction and demand lines that every training brief here holds.
    assert report["template_lines"] == 4
    assert report["nearest_brief_shared_lines"]["max"] == 0.0
    assert report["nearest_site_set_jaccard"]["max"] == 0.0
