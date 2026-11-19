"""The paper's configuration: every fit, dataset, simulator config and encoder spec is complete and portable."""
import importlib.util
import json

from cwm import encoders, registry

TAG_FITS = dict(final=36, dinob=33, limits=36, blue32k=18, blue128k=12, hist=162, dial=12, load=6, enc4=72,
                original=33, sweep=126, boat=20, conditional=5, planning=30)


def test_every_tag_expands_to_the_paper_fits():
    assert {t: len(registry.fits(t)) for t in registry.tags()} == TAG_FITS


def test_fits_name_existing_datasets_and_encoders():
    datasets, specs = registry.datasets(), {p.stem for p in encoders.SPECS.glob("*.json")}
    for tag in registry.tags():
        for f in registry.fits(tag):
            assert f["dataset"] in datasets and f["encoder"] in specs


def test_every_simulated_dataset_has_a_config_and_shared_entries_exist():
    for name, d in registry.datasets().items():
        if d["simulator"] in {"boat", "corpus"}:
            continue
        spec = registry.simulator(name)
        assert spec["parents"] >= 8192 and "benchmark_design" in spec
        for key in ("population", "readouts", "epsilon_readout"):
            assert d.get(key, name) in registry.datasets()


def test_configs_hold_no_local_paths():
    for path in registry.CONFIGS.rglob("*"):
        if path.suffix in {".json", ".yaml"}:
            text = path.read_text()
            assert "/mnt/" not in text and "/home/" not in text and "/tmp/" not in text, path


def test_encoder_specs_pin_a_revision_and_weights():
    for path in encoders.SPECS.glob("*.json"):
        s = json.loads(path.read_text())
        assert len(s["revision"]) == 40 and s["pool"] in {"native", "patch_mean", "video_clip"}
        assert len(s["state_sha256"]) == 64


def test_planning_reuses_the_final_fits():
    shared = {f["key"] for t in ("final", "blue32k") for f in registry.fits(t)}
    assert {f["key"] for f in registry.fits("planning")} <= shared


def test_reproduce_lists_existing_scripts_datasets_and_encoders():
    spec = importlib.util.spec_from_file_location("reproduce", registry.REPO / "experiments" / "reproduce.py")
    reproduce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reproduce)
    names = set(registry.datasets()) | {f"{n}_val" for n in registry.datasets()} | set(registry.tags())
    names |= {p.stem for p in encoders.SPECS.glob("*.json")} | {"download", "encode", "replan", "oneshot", "teaser",
                                                                 "field", "physical", "dial", "pendulum", "sweep"}
    for script in reproduce.SCRIPTS:
        lines = reproduce.commands(script)
        assert len(lines) == len(set(lines)) and lines
        for line in lines:
            words = line.split()
            assert (registry.REPO / words[1]).exists(), line
            assert all(w in names for w in words[2:] if not w.startswith("--")), line
    assert reproduce.commands("results")[-1] == "python experiments/5_paper/results.py"
