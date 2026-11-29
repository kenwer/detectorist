"""Tests for ModelDownloader.

QNetworkAccessManager serves file:// URLs, so a folder in tmp_path stands in
for the download server and nothing touches the network. The downloader is
driven through its public methods and observed through its signals and the
files it leaves behind.
"""

import json
import os

import pytest
from PySide6.QtCore import QUrl

from detectorist import model_downloader
from detectorist.model_downloader import ManifestEntry


def file_url(path) -> str:
    return QUrl.fromLocalFile(str(path)).toString()


@pytest.fixture
def remote(tmp_path):
    """The folder playing the download server, holding two model files."""
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "a.onnx").write_bytes(b"model-a")
    (remote / "b.onnx").write_bytes(b"model-b")
    return remote


@pytest.fixture
def target(tmp_path):
    """The local models folder downloads are written to."""
    target = tmp_path / "target"
    target.mkdir()
    return target


@pytest.fixture
def no_classifiers(monkeypatch, remote):
    """Serve an empty classifier manifest, for tests about the detection model manifest."""
    (remote / "classifiers.json").write_text("[]")
    monkeypatch.setattr(model_downloader, "CLASSIFICATION_MODELS_MANIFEST_URL", file_url(remote / "classifiers.json"))


def entry(remote, filename, **extra) -> ManifestEntry:
    return ManifestEntry(name=filename.split(".")[0].upper(), url=file_url(remote / filename), **extra)


def record_events(downloader) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    downloader.download_started.connect(lambda filename: events.append(("started", filename)))
    downloader.download_finished.connect(lambda filename: events.append(("finished", filename)))
    downloader.download_error.connect(lambda message: events.append(("error", message)))
    return events


def test_cached_manifest_names_current_and_superseded_files(make_downloader, target):
    (target / "models.json").write_text(json.dumps([
        {"name": "Fish", "url": "https://example.org/fish-v2.onnx", "supersedes": ["fish-v1.onnx"]},
        {"name": "Bee", "url": "https://example.org/bee.onnx"},
    ]))

    downloader = make_downloader(target)

    assert downloader.filename_to_name == {"fish-v2.onnx": "Fish", "fish-v1.onnx": "Fish", "bee.onnx": "Bee"}


def test_superseded_name_never_replaces_a_current_file_name(make_downloader, target):
    (target / "models.json").write_text(json.dumps([
        {"name": "Kept", "url": "https://example.org/kept.onnx"},
        {"name": "New", "url": "https://example.org/new.onnx", "supersedes": ["kept.onnx"]},
    ]))

    assert make_downloader(target).filename_to_name["kept.onnx"] == "Kept"


def test_successor_of_names_the_model_that_supersedes_a_file(make_downloader, target):
    (target / "models.json").write_text(json.dumps([
        {"name": "Fish", "url": "https://example.org/fish-v2.onnx", "supersedes": ["fish-v1.onnx"]},
        {"name": "Kept", "url": "https://example.org/kept.onnx"},
        {"name": "New", "url": "https://example.org/new.onnx", "supersedes": ["kept.onnx"]},
    ]))

    downloader = make_downloader(target)

    assert downloader.successor_of("fish-v1.onnx") == "fish-v2.onnx"
    assert downloader.successor_of("fish-v2.onnx") is None
    assert downloader.successor_of("unknown.onnx") is None
    # A file the manifest still offers is current, whatever else claims to supersede it
    assert downloader.successor_of("kept.onnx") is None


def test_resolve_finds_an_installed_model_by_file_or_manifest_name(make_downloader, target):
    (target / "models.json").write_text(json.dumps([
        {"name": "Reef Fish", "url": "https://example.org/fish-v2.onnx", "supersedes": ["fish-v1.onnx"]},
    ]))
    downloader = make_downloader(target)
    installed = ["fish-v2.onnx", "bee.onnx.gz"]

    assert downloader.resolve("fish-v2.onnx", installed) == "fish-v2.onnx"
    assert downloader.resolve("BEE", installed) == "bee.onnx.gz"
    assert downloader.resolve("reef fish", installed) == "fish-v2.onnx"
    assert downloader.resolve("fish-v1.onnx", installed) == "fish-v2.onnx"
    assert downloader.resolve("shark", installed) is None


def test_outdated_models_are_installed_models_with_a_newer_version(make_downloader, target):
    (target / "models.json").write_text(json.dumps([
        {"name": "Fish", "url": "https://example.org/fish-v2.onnx", "supersedes": ["fish-v1.onnx"]},
        {"name": "Bee", "url": "https://example.org/bee-v2.onnx", "supersedes": ["bee-v1.onnx"]},
        {"name": "Ant", "url": "https://example.org/ant-v2.onnx", "supersedes": ["ant-v1.onnx"]},
        {"name": "Wasp", "url": "https://example.org/wasp-v2.onnx", "supersedes": ["wasp-v1.onnx"]},
        {"name": "Moth", "url": "https://example.org/moth.onnx"},
    ]))
    write_classifier_manifest(target, [
        {"name": "Species", "url": "https://example.org/species-v2.onnx", "supersedes": ["species-v1.onnx"]},
    ])
    for filename in ("fish-v1.onnx", "bee-v1.onnx", "bee-v2.onnx", "wasp-v1.onnx", "classifiers/species-v1.onnx"):
        (target / filename).write_bytes(b"installed")
    # The superseded file in the other folder does not count
    (target / "classifiers" / "ant-v1.onnx").write_bytes(b"installed")

    downloader = make_downloader(target)

    # Bee's new version is on disk already, Ant's old one is in the wrong folder, Moth supersedes nothing
    assert [m["name"] for m in downloader.outdated_models()] == ["Fish", "Wasp", "Species"]


def test_outdated_models_leave_out_the_model_being_downloaded(qtbot, make_downloader, stalled_server, target):
    model = {"name": "Fish", "url": f"{stalled_server.url}/fish-v2.onnx", "supersedes": ["fish-v1.onnx"]}
    (target / "models.json").write_text(json.dumps([model]))
    (target / "fish-v1.onnx").write_bytes(b"installed")
    downloader = make_downloader(target)

    downloader.download([model])
    qtbot.waitUntil(stalled_server.requested.is_set)
    assert downloader.outdated_models() == []

    downloader.cancel()
    assert downloader.outdated_models() == [model]


def test_missing_or_corrupt_cached_manifest_gives_no_names(make_downloader, target):
    assert make_downloader(target).filename_to_name == {}

    (target / "models.json").write_text("not json")
    assert make_downloader(target).filename_to_name == {}


def test_fetch_manifest_emits_the_parsed_list(qtbot, make_downloader, monkeypatch, remote, target, no_classifiers):
    manifest = [entry(remote, "a.onnx")]
    (remote / "models.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", file_url(remote / "models.json"))
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.manifest_loaded) as loaded:
        downloader.fetch_manifest()

    assert loaded.args == [manifest]
    assert downloader.filename_to_name == {"a.onnx": "A"}


def test_fetch_manifest_reports_a_missing_manifest_but_no_download_error(qtbot, make_downloader, target):
    # The autouse _no_network fixture points DETECTION_MODELS_MANIFEST_URL at a missing file
    downloader = make_downloader(target)
    events = record_events(downloader)

    with qtbot.waitSignal(downloader.manifest_error) as failed:
        downloader.fetch_manifest()

    assert failed.args[0].startswith("Failed to fetch manifest")
    assert events == []


def test_fetch_manifest_reports_invalid_json(qtbot, make_downloader, monkeypatch, remote, target):
    (remote / "models.json").write_text("not json")
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", file_url(remote / "models.json"))
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.manifest_error) as failed:
        downloader.fetch_manifest()

    assert failed.args[0].startswith("Invalid manifest")


def test_fetch_manifest_joins_a_fetch_that_is_still_running(qtbot, make_downloader, monkeypatch, gated_server, target, no_classifiers):
    gated_server.body = json.dumps([{"name": "A", "url": "https://example.org/a.onnx"}]).encode()
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", f"{gated_server.url}/models.json")
    downloader = make_downloader(target)
    loaded = []
    downloader.manifest_loaded.connect(loaded.append)

    downloader.fetch_manifest()
    qtbot.waitUntil(lambda: gated_server.requests == 1)
    downloader.fetch_manifest()
    gated_server.gate.set()
    qtbot.waitUntil(lambda: len(loaded) == 1)
    qtbot.wait(100)

    assert len(loaded) == 1
    assert gated_server.requests == 1
    # Once it is answered, a new fetch goes out again
    with qtbot.waitSignal(downloader.manifest_loaded):
        downloader.fetch_manifest()
    assert gated_server.requests == 2


def test_manifest_fetch_gives_up_on_a_server_that_does_not_answer(qtbot, make_downloader, monkeypatch, gated_server, target):
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", f"{gated_server.url}/models.json")
    monkeypatch.setattr(model_downloader, "MANIFEST_TIMEOUT_MS", 200)
    downloader = make_downloader(target)

    # The gate stays closed, so only the timeout can end the request
    with qtbot.waitSignal(downloader.manifest_error, timeout=3000) as failed:
        downloader.fetch_manifest()

    assert failed.args[0].startswith("Failed to fetch manifest")


@pytest.mark.parametrize("body", [b"not json", b'{"name": "not a list"}'])
def test_unusable_manifest_from_the_network_keeps_the_cached_one(qtbot, make_downloader, monkeypatch, gated_server, target, body):
    cached = [{"name": "A", "url": "https://example.org/a.onnx"}]
    (target / "models.json").write_text(json.dumps(cached))
    gated_server.body = body
    gated_server.gate.set()
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", f"{gated_server.url}/models.json")
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.manifest_error) as failed:
        downloader.fetch_manifest()

    assert failed.args[0].startswith("Invalid manifest")
    assert downloader.cached_manifest == cached
    assert json.loads((target / "models.json").read_text()) == cached


def test_queued_models_download_in_order(qtbot, make_downloader, remote, target):
    downloader = make_downloader(target)
    events = record_events(downloader)

    with qtbot.waitSignal(downloader.all_downloads_finished):
        downloader.download([entry(remote, "a.onnx"), entry(remote, "b.onnx")])

    assert events == [("started", "a.onnx"), ("finished", "a.onnx"), ("started", "b.onnx"), ("finished", "b.onnx")]
    assert (target / "a.onnx").read_bytes() == b"model-a"
    assert (target / "b.onnx").read_bytes() == b"model-b"
    assert sorted(os.listdir(target)) == ["a.onnx", "b.onnx"]  # no .part files left
    assert downloader.is_downloading is False


def test_state_while_a_download_is_active(qtbot, make_downloader, remote, target):
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.all_downloads_finished):
        downloader.download([entry(remote, "a.onnx"), entry(remote, "b.onnx")])
        # Nothing has been delivered yet: the replies arrive through the event loop
        assert downloader.is_downloading is True
        assert downloader.current_filename == "a.onnx"
        assert downloader.queued_filenames == ["b.onnx"]
        assert downloader.active_filenames == {"a.onnx", "b.onnx"}


def test_download_replaces_an_existing_file(qtbot, make_downloader, remote, target):
    (target / "a.onnx").write_bytes(b"stale")
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.all_downloads_finished):
        downloader.download([entry(remote, "a.onnx")])

    assert (target / "a.onnx").read_bytes() == b"model-a"


def test_finished_download_deletes_the_files_it_supersedes(qtbot, make_downloader, remote, target):
    model = entry(remote, "a.onnx", supersedes=["a-old.onnx"])
    (target / "models.json").write_text(json.dumps([model]))
    (target / "a-old.onnx").write_bytes(b"old")
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.all_downloads_finished):
        downloader.download([model])

    assert not (target / "a-old.onnx").exists()
    assert (target / "a.onnx").exists()


def test_failed_download_reports_the_error_and_drops_the_queue(qtbot, make_downloader, remote, target):
    downloader = make_downloader(target)
    events = record_events(downloader)

    with qtbot.waitSignal(downloader.download_error) as failed:
        downloader.download([entry(remote, "missing.onnx"), entry(remote, "b.onnx")])

    assert failed.args[0].startswith("Download failed")
    assert ("started", "b.onnx") not in events
    assert os.listdir(target) == []
    assert downloader.is_downloading is False


def test_cancel_stops_the_download_and_drops_the_queue(qtbot, make_downloader, stalled_server, target):
    downloader = make_downloader(target)
    events = record_events(downloader)

    downloader.download([{"name": "A", "url": f"{stalled_server.url}/a.onnx"}, {"name": "B", "url": f"{stalled_server.url}/b.onnx"}])
    qtbot.waitUntil(stalled_server.requested.is_set)
    with qtbot.waitSignal(downloader.download_cancelled):
        downloader.cancel()

    assert downloader.is_downloading is False
    assert downloader.queued_filenames == []
    # current_filename still names the cancelled file, active_filenames does not
    assert downloader.active_filenames == set()
    assert os.listdir(target) == []  # the partial file is removed
    # A cancel the user asked for is not a failed download
    assert events == [("started", "a.onnx")]


def write_classifier_manifest(folder, manifest):
    (folder / "classifiers").mkdir(exist_ok=True)
    (folder / "classifiers" / "models.json").write_text(json.dumps(manifest))


def test_classifiers_are_the_entries_of_the_classifier_manifest(make_downloader, target):
    (target / "models.json").write_text(json.dumps([{"name": "Fish", "url": "https://example.org/fish.onnx"}]))
    write_classifier_manifest(target, [
        {"name": "Species", "url": "https://example.org/species-v2.onnx.gz",
         "classifies": ["Fish*"], "supersedes": ["species-v1.onnx.gz"]},
        {"name": "Anything", "url": "https://example.org/anything.onnx.gz"},
    ])

    downloader = make_downloader(target)

    assert downloader.classifier_patterns == {
        "species-v2.onnx.gz": ["Fish*"],
        "species-v1.onnx.gz": ["Fish*"],
        # An entry that does not say is taken to apply to everything
        "anything.onnx.gz": ["*"],
    }
    assert downloader.filename_to_name == {"fish.onnx": "Fish", "species-v2.onnx.gz": "Species",
                                           "species-v1.onnx.gz": "Species", "anything.onnx.gz": "Anything"}


def test_classifier_the_manifest_does_not_know_names_every_class(make_downloader, target):
    write_classifier_manifest(target, [{"name": "Species", "url": "https://example.org/species.onnx", "classifies": ["Fish*"]}])

    downloader = make_downloader(target)

    assert downloader.classifies("species.onnx") == ["Fish*"]
    assert downloader.classifies("mine.onnx") == ["*"]


def test_entries_are_downloaded_to_the_folder_of_their_manifest(make_downloader, target):
    (target / "models.json").write_text(json.dumps([{"name": "Fish", "url": "https://example.org/fish.onnx"}]))
    write_classifier_manifest(target, [{"name": "Species", "url": "https://example.org/species.onnx"}])
    downloader = make_downloader(target)

    fish, species = downloader.cached_manifest

    assert downloader.model_dir(fish) == str(target)
    assert downloader.model_dir(species) == str(target / "classifiers")
    assert downloader.classifiers_dir == str(target / "classifiers")


def test_top_level_entries_of_an_unknown_kind_are_left_out(make_downloader, target):
    # What a later release might add, and this one must not offer as a detection model
    (target / "models.json").write_text(json.dumps([
        {"name": "Fish", "url": "https://example.org/fish.onnx"},
        {"name": "Tracker", "url": "https://example.org/tracker.onnx", "kind": "tracker"},
        {"name": "Species", "url": "https://example.org/species.onnx", "kind": "classifier"},
    ]))

    downloader = make_downloader(target)

    assert downloader.filename_to_name == {"fish.onnx": "Fish"}
    assert downloader.classifier_patterns == {}


def test_fetch_manifest_reports_both_manifests_in_one_signal(qtbot, make_downloader, monkeypatch, remote, target):
    detectors = [entry(remote, "a.onnx")]
    classifiers = [entry(remote, "b.onnx", classifies=["A*"])]
    (remote / "models.json").write_text(json.dumps(detectors))
    (remote / "classifiers.json").write_text(json.dumps(classifiers))
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", file_url(remote / "models.json"))
    monkeypatch.setattr(model_downloader, "CLASSIFICATION_MODELS_MANIFEST_URL", file_url(remote / "classifiers.json"))
    downloader = make_downloader(target)
    loaded = []
    downloader.manifest_loaded.connect(loaded.append)

    with qtbot.waitSignal(downloader.manifest_loaded):
        downloader.fetch_manifest()
    qtbot.wait(100)

    assert loaded == [detectors + [classifiers[0] | {"kind": "classifier"}]]
    assert downloader.classifier_patterns == {"b.onnx": ["A*"]}


def test_failed_classifier_manifest_keeps_the_fresh_detection_models(qtbot, make_downloader, monkeypatch, remote, target):
    write_classifier_manifest(target, [{"name": "Cached", "url": "https://example.org/cached.onnx"}])
    (remote / "models.json").write_text(json.dumps([entry(remote, "a.onnx")]))
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", file_url(remote / "models.json"))
    # The autouse _no_network fixture points CLASSIFICATION_MODELS_MANIFEST_URL at a missing file
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.manifest_error) as failed:
        downloader.fetch_manifest()

    assert failed.args[0].startswith("Failed to fetch classifier manifest")
    assert downloader.filename_to_name == {"a.onnx": "A", "cached.onnx": "Cached"}


def test_fetched_manifests_are_cached_in_their_folders(qtbot, make_downloader, monkeypatch, gated_server, target):
    gated_server.body = json.dumps([{"name": "A", "url": "https://example.org/a.onnx"}]).encode()
    gated_server.gate.set()
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", f"{gated_server.url}/models.json")
    monkeypatch.setattr(model_downloader, "CLASSIFICATION_MODELS_MANIFEST_URL", f"{gated_server.url}/classifiers/models.json")
    downloader = make_downloader(target)

    with qtbot.waitSignal(downloader.manifest_loaded):
        downloader.fetch_manifest()

    assert (target / "models.json").read_bytes() == gated_server.body
    assert (target / "classifiers" / "models.json").read_bytes() == gated_server.body


def test_classifier_download_goes_to_the_classifiers_folder(qtbot, make_downloader, remote, target):
    write_classifier_manifest(target, [entry(remote, "a.onnx", supersedes=["a-old.onnx"])])
    (target / "classifiers" / "a-old.onnx").write_bytes(b"old")
    downloader = make_downloader(target)
    events = record_events(downloader)

    with qtbot.waitSignal(downloader.all_downloads_finished):
        downloader.download(downloader.cached_manifest)

    assert events == [("started", "a.onnx"), ("finished", "a.onnx")]
    assert (target / "classifiers" / "a.onnx").read_bytes() == b"model-a"
    assert sorted(os.listdir(target / "classifiers")) == ["a.onnx", "models.json"]
    assert sorted(os.listdir(target)) == ["classifiers"]
