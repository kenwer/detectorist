"""Tests for the export planner: crop rectangles and file names."""

from dataclasses import replace

import pytest

from detectorist.export_planner import (
    CropMode,
    CropSettings,
    ExportOptions,
    ImageFiles,
    NamePrefix,
    Require,
    plan_crops,
    safe_name,
    taxon_prefix,
)
from detectorist.structures import Detection, RankedName, Taxonomy

# The planner reads only a Detection's box and score. Class names come from
# the model's metadata (e.g. 'Fish', 'Apoidea') and are all alike within one
# run, since the specialized models are single-class.
D1 = Detection((100, 200, 50, 80), 0.9, "Fish")
D2 = Detection((400, 100, 120, 60), 0.7, "Fish")
D3 = Detection((300, 300, 40, 40), 0.95, "Fish")
DETECTIONS = [D1, D2, D3]

HEIGHT, WIDTH = 400, 600


def plan(detections, mode, padding, aspect, height=HEIGHT, width=WIDTH):
    return plan_crops(detections, height, width, CropSettings(mode=mode, padding=padding, aspect=aspect))


def test_no_detections_yields_no_crops():
    assert plan([], CropMode.MOST_CONFIDENT_DETECTION, 0.1, (1, 1)) == []


def test_top_confidence_picks_highest_score():
    # D3 wins on score. With no padding its 40x40 box is already square
    assert plan(DETECTIONS, CropMode.MOST_CONFIDENT_DETECTION, 0.0, (1, 1)) == [(300, 300, 40, 40)]


def test_top_confidence_with_padding_and_aspect():
    assert plan(DETECTIONS, CropMode.MOST_CONFIDENT_DETECTION, 0.1, (3, 2)) == [(284, 296, 72, 48)]


def test_most_centered_picks_detection_closest_to_image_center():
    # The image center is (300, 200) and D3's center (320, 320) is closest to it
    assert plan(DETECTIONS, CropMode.MOST_CENTERED, 0.1, (2, 3)) == [(296, 284, 48, 72)]


def test_each_object_yields_one_crop_per_detection():
    assert plan(DETECTIONS, CropMode.EACH_OBJECT, 0.1, (1, 1)) == [
        (77, 192, 96, 96),
        (388, 58, 144, 144),
        (296, 296, 48, 48),
    ]


def test_crop_is_translated_back_inside_the_image():
    # Padding pushes the box past the top-left corner; it gets moved to (0, 0)
    assert plan([Detection((0, 0, 60, 60), 0.5, "c")], CropMode.MOST_CONFIDENT_DETECTION, 0.5, (1, 1)) == [(0, 0, 120, 120)]


def test_crop_larger_than_image_is_scaled_down():
    assert plan([Detection((10, 10, 500, 350), 0.5, "c")], CropMode.MOST_CONFIDENT_DETECTION, 0.5, (1, 1)) == [(60, 0, 400, 400)]


def test_wide_box_with_tall_target_ratio():
    assert plan([Detection((50, 50, 300, 30), 0.5, "c")], CropMode.MOST_CONFIDENT_DETECTION, 0.0, (9, 16)) == [(87, 0, 225, 400)]


def test_source_image_aspect_follows_each_image():
    # The same box and settings yield a landscape crop in a landscape image
    # and a portrait crop in a portrait image
    box = [Detection((100, 100, 40, 40), 0.5, "c")]
    assert plan(box, CropMode.MOST_CONFIDENT_DETECTION, 0.0, "source-image", height=400, width=600) == [(90, 100, 60, 40)]
    assert plan(box, CropMode.MOST_CONFIDENT_DETECTION, 0.0, "source-image", height=600, width=400) == [(100, 90, 40, 60)]


@pytest.mark.parametrize("box", [(50, 50, 0, 0), (50, 50, 20, 0), (50, 50, 0, 20)])
def test_zero_area_detection_yields_no_crop(box):
    assert plan([Detection(box, 0.5, "c")], CropMode.MOST_CONFIDENT_DETECTION, 0.0, "detection-frame") == []


def test_zero_area_detection_is_ignored_next_to_usable_ones():
    # The empty box scores highest, yet the crop frames the best box with an area
    empty = Detection((50, 50, 20, 0), 0.99, "c")
    assert plan([empty, D3], CropMode.MOST_CONFIDENT_DETECTION, 0.0, (1, 1)) == [(300, 300, 40, 40)]


def taxonomy(family, genus, species):
    return Taxonomy(RankedName("Fam", family), RankedName("Gen", genus), RankedName("Gen_spec", species))


def plan_best(detections, taxonomy_by_box, threshold=0.5):
    settings = CropSettings(mode=CropMode.BEST_CLASSIFICATION, padding=0.0, aspect="detection-frame", taxon_confidence=threshold)
    return plan_crops(detections, HEIGHT, WIDTH, settings, taxonomy_by_box)


class TestBestClassification:
    def test_deeper_rank_beats_higher_score_at_a_shallower_rank(self):
        # D1 is named to the genus with a near certain score, D2 to the species with a modest one
        taxonomies = {D1.box: taxonomy(0.99, 0.97, 0.48), D2.box: taxonomy(0.90, 0.70, 0.55)}
        assert plan_best(DETECTIONS, taxonomies) == [D2.box]

    def test_higher_score_wins_at_the_same_rank(self):
        taxonomies = {D1.box: taxonomy(0.99, 0.98, 0.60), D2.box: taxonomy(0.90, 0.80, 0.70)}
        assert plan_best(DETECTIONS, taxonomies) == [D2.box]

    def test_detection_score_breaks_a_tie(self):
        # D1 (0.9) and D2 (0.7) are named alike, D1 is the more confident detection
        taxonomies = {D1.box: taxonomy(0.9, 0.8, 0.7), D2.box: taxonomy(0.9, 0.8, 0.7)}
        assert plan_best(DETECTIONS, taxonomies) == [D1.box]

    def test_an_identified_detection_beats_unclassified_ones(self):
        # D3 is the most confident detection but was never classified
        taxonomies = {D2.box: taxonomy(0.6, 0.3, 0.1)}
        assert plan_best(DETECTIONS, taxonomies) == [D2.box]

    def test_without_any_identification_the_most_confident_detection_wins(self):
        taxonomies = {D1.box: taxonomy(0.4, 0.3, 0.2), D2.box: taxonomy(0.45, 0.4, 0.3)}
        assert plan_best(DETECTIONS, taxonomies) == [D3.box]

    def test_without_taxonomies_the_most_confident_detection_wins(self):
        assert plan_best(DETECTIONS, {}) == [D3.box]

    def test_threshold_decides_the_depth(self):
        taxonomies = {D1.box: taxonomy(0.99, 0.97, 0.48), D2.box: taxonomy(0.90, 0.70, 0.55)}
        # At 0.4 both are named to the species, and D2 scores higher there
        assert plan_best(DETECTIONS, taxonomies, threshold=0.4) == [D2.box]
        # At 0.6 neither species counts, and D1's genus scores higher
        assert plan_best(DETECTIONS, taxonomies, threshold=0.6) == [D1.box]


EDGE = Detection((0, 0, 10, 10), 0.9, "Crab")
CENTER = Detection((45, 45, 10, 10), 0.6, "Fish")


def whole_image_name(detections, mode):
    options = ExportOptions(CropSettings(mode, 0.0, "detection-frame"), image_files=ImageFiles.WHOLE)
    (planned,) = options.plan("IMG.jpg", detections, 100, 100, {})
    return planned.name


def test_each_crop_is_named_by_the_detection_it_frames():
    planned = ExportOptions(CropSettings(CropMode.EACH_OBJECT, 0.0, (1, 1))).plan("IMG.jpg", [EDGE, CENTER], 100, 100, {})
    assert [file.name for file in planned] == ["Crab_IMG_crop_1.jpg", "Fish_IMG_crop_2.jpg"]


@pytest.mark.parametrize(("mode", "expected"), [
    (CropMode.MOST_CONFIDENT_DETECTION, "Crab_IMG.jpg"),
    (CropMode.EACH_OBJECT, "Crab_IMG.jpg"),
    (CropMode.MOST_CENTERED, "Fish_IMG.jpg"),
])
def test_a_whole_image_is_named_by_the_detection_the_crop_mode_picks(mode, expected):
    assert whole_image_name([EDGE, CENTER], mode) == expected


def test_a_whole_image_is_named_by_the_top_score_when_no_box_has_area():
    flat = [Detection((0, 0, 5, 0), 0.6, "Fish"), Detection((0, 0, 0, 5), 0.9, "Crab")]
    assert whole_image_name(flat, CropMode.MOST_CENTERED) == "Crab_IMG.jpg"


def test_a_crop_without_area_falls_back_to_a_whole_image():
    flat = [Detection((0, 0, 5, 0), 0.6, "Fish")]
    (planned,) = ExportOptions(CropSettings(CropMode.EACH_OBJECT, 0.0, (1, 1))).plan("IMG.jpg", flat, 100, 100, {})
    assert planned == (None, "Fish_IMG.jpg")


FULL = [RankedName("Pomacentridae", 0.99), RankedName("Amphiprion", 0.97), RankedName("Amphiprion_ocellaris", 0.9)]


@pytest.mark.parametrize("name, safe", [("Amphiprion_sp.", "Amphiprion_sp"), ('a:b*c?"<>|', "a_b_c_____"), ("ok", "ok")])
def test_safe_name_replaces_characters_windows_rejects(name, safe):
    assert safe_name(name) == safe


def test_taxon_prefix_makes_species_names_safe():
    odd = [RankedName("Fam:x", 1.0), RankedName("Gen", 1.0), RankedName("Gen_sp.", 1.0)]
    assert taxon_prefix(odd) == "Fam_x_Gen_sp"


@pytest.mark.parametrize(("ranks", "prefix"), [
    (FULL, "Pomacentridae_Amphiprion_ocellaris"),
    (FULL[:2], "Pomacentridae_Amphiprion_unidentified"),
    (FULL[:1], "Pomacentridae_unidentified"),
    ([], "unidentified"),
])
def test_taxon_prefix_names_the_identified_ranks_then_unidentified(ranks, prefix):
    assert taxon_prefix(ranks) == prefix


def test_taxon_prefix_makes_names_safe_for_windows():
    assert taxon_prefix([RankedName("Fam:ily", 1.0)]) == "Fam_ily_unidentified"


SETTINGS = CropSettings(mode=CropMode.EACH_OBJECT, padding=0.0, aspect="detection-frame", taxon_confidence=0.5)
FISH = Detection((10, 10, 20, 20), 0.9, "Fish")
OTHER = Detection((40, 10, 10, 10), 0.8, "Fish")
TAXONOMY = {FISH.box: Taxonomy(FULL[0], FULL[1], FULL[2]),
            OTHER.box: Taxonomy(FULL[0], FULL[1], RankedName("Amphiprion_ocellaris", 0.3))}


def names(detections, image_files=ImageFiles.CROPS, name_prefix=NamePrefix.TAXA, has_classifier=True,
          settings=SETTINGS):
    options = ExportOptions(settings, image_files=image_files, name_prefix=name_prefix,
                            has_classifier=has_classifier, require=Require.NONE)
    return [file.name for file in options.plan("IMG.jpg", detections, 48, 64, TAXONOMY)]


def test_plan_names_each_crop_by_its_taxa():
    assert names([FISH, OTHER]) == ["Pomacentridae_Amphiprion_ocellaris_IMG_crop_1.jpg",
                                    "Pomacentridae_Amphiprion_unidentified_IMG_crop_2.jpg"]


def test_plan_by_class_ignores_the_taxa():
    assert names([FISH], name_prefix=NamePrefix.CLASS) == ["Fish_IMG_crop_1.jpg"]


def test_plan_by_class_and_taxa_names_the_class_first():
    assert names([FISH], name_prefix=NamePrefix.CLASS_AND_TAXA) == ["Fish_Pomacentridae_Amphiprion_ocellaris_IMG_crop_1.jpg"]


def test_plan_without_a_prefix_keeps_the_file_name():
    assert names([FISH], name_prefix=NamePrefix.NONE) == ["IMG_crop_1.jpg"]
    assert names([FISH], image_files=ImageFiles.WHOLE, name_prefix=NamePrefix.NONE) == ["IMG.jpg"]
    assert names([], name_prefix=NamePrefix.NONE) == ["IMG.jpg"]


def test_plan_without_image_files_plans_nothing():
    options = ExportOptions(SETTINGS, image_files=ImageFiles.NONE, has_classifier=True, require=Require.NONE)
    assert options.plan("IMG.jpg", [FISH], 48, 64, TAXONOMY) == []
    assert options.plan("IMG.jpg", [], 48, 64, {}) == []


def test_plan_without_crop_copies_the_whole_image_once():
    options = ExportOptions(SETTINGS, image_files=ImageFiles.WHOLE, has_classifier=True)
    (planned,) = options.plan("IMG.jpg", [FISH, OTHER], 48, 64, TAXONOMY)
    assert planned == (None, "Pomacentridae_Amphiprion_ocellaris_IMG.jpg")


def test_plan_by_taxa_without_a_classifier_names_by_class():
    assert names([FISH], has_classifier=False) == ["Fish_IMG_crop_1.jpg"]


def test_plan_of_an_image_without_detections():
    assert names([]) == ["no-detection_IMG.jpg"]


# Scores higher than FISH, but the classifier names no family for it
UNKNOWN = Detection((30, 30, 10, 10), 0.95, "Fish")
WITH_UNKNOWN = {**TAXONOMY, UNKNOWN.box: Taxonomy(RankedName("Pomacentridae", 0.2), FULL[1], FULL[2])}


def required_names(detections, require=Require.FAMILY, has_classifier=True,
                   mode=CropMode.EACH_OBJECT, image_files=ImageFiles.CROPS):
    options = ExportOptions(replace(SETTINGS, mode=mode), image_files=image_files, has_classifier=has_classifier,
                            require=require)
    return [file.name for file in options.plan("IMG.jpg", detections, 48, 64, WITH_UNKNOWN)]


def test_plan_requiring_a_detection_skips_an_image_without_one():
    assert required_names([], require=Require.DETECTION) == []
    assert required_names([], require=Require.DETECTION, has_classifier=False) == []


def test_plan_requiring_the_family_leaves_out_their_crops():
    assert required_names([FISH, UNKNOWN]) == ["Pomacentridae_Amphiprion_ocellaris_IMG_crop_1.jpg"]


def test_plan_requiring_the_family_lets_the_crop_mode_pick_among_the_identified():
    assert required_names([FISH, UNKNOWN], mode=CropMode.MOST_CONFIDENT_DETECTION) == [
        "Pomacentridae_Amphiprion_ocellaris_IMG_crop_1.jpg"]
    assert required_names([FISH, UNKNOWN], image_files=ImageFiles.WHOLE) == ["Pomacentridae_Amphiprion_ocellaris_IMG.jpg"]


def test_plan_requiring_the_family_skips_an_image_without_an_identified_detection():
    assert required_names([UNKNOWN]) == []


def test_plan_counts_a_detection_the_classifier_failed_on_as_unidentified():
    assert required_names([Detection((1, 1, 5, 5), 0.9, "Fish")]) == []


@pytest.mark.parametrize(("require", "has_classifier"), [
    (Require.NONE, True),
    (Require.DETECTION, True),
    # Without a classifier nothing is identified, so a detection is required instead
    (Require.FAMILY, False),
])
def test_plan_keeps_unidentified_detections_unless_the_family_is_required(require, has_classifier):
    assert len(required_names([FISH, UNKNOWN], require=require, has_classifier=has_classifier)) == 2


def test_plan_requiring_the_family_without_a_classifier_requires_a_detection():
    assert required_names([], has_classifier=False) == []


@pytest.mark.parametrize("prefix", list(NamePrefix))
def test_name_prefix_is_made_of_its_flags(prefix):
    assert NamePrefix.from_flags(prefix.has_class, prefix.has_taxa) is prefix


@pytest.mark.parametrize(("image_files", "name_prefix", "has_classifier", "scheme"), [
    (ImageFiles.CROPS, NamePrefix.TAXA, True, "<Family>_<Genus>_<Species>_<Filename>_crop_<n>.HIF"),
    (ImageFiles.CROPS, NamePrefix.CLASS_AND_TAXA, True, "<Class>_<Family>_<Genus>_<Species>_<Filename>_crop_<n>.HIF"),
    (ImageFiles.CROPS, NamePrefix.CLASS, True, "<Class>_<Filename>_crop_<n>.HIF"),
    (ImageFiles.CROPS, NamePrefix.TAXA, False, "<Class>_<Filename>_crop_<n>.HIF"),
    (ImageFiles.WHOLE, NamePrefix.NONE, True, "<Filename>.HIF"),
])
def test_name_scheme_spells_out_what_plan_names(image_files, name_prefix, has_classifier, scheme):
    options = ExportOptions(SETTINGS, image_files=image_files, name_prefix=name_prefix,
                            has_classifier=has_classifier)
    assert options.name_scheme(".HIF") == scheme


@pytest.mark.parametrize(("image_files", "name", "scheme"), [
    (ImageFiles.CROPS, "Fish_IMG_ARW_crop_1.png", "<Class>_<Filename>_ARW_crop_<n>.png"),
    (ImageFiles.WHOLE, "Fish_IMG.ARW", "<Class>_<Filename>.ARW"),
])
def test_crops_of_a_raw_image_are_named_as_the_png_files_they_are(image_files, name, scheme):
    options = ExportOptions(SETTINGS, image_files=image_files)
    assert [file.name for file in options.plan("IMG.ARW", [FISH], 48, 64, {})] == [name]
    assert options.name_scheme(".ARW") == scheme


def test_crops_of_images_that_differ_in_the_extension_do_not_share_a_name():
    options = ExportOptions(SETTINGS)
    names = [options.plan(name, [FISH], 48, 64, {})[0].name.lower()
             for name in ("IMG.ARW", "IMG.CR3", "IMG.PNG", "IMG.JPG")]
    assert len(set(names)) == len(names)
