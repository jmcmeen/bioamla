"""Tests for predictions_to_annotations (inference -> reviewable annotations)."""

from bioamla.datasets import predictions_to_annotations


class TestPredictionsToAnnotations:
    def test_segmented_inference_rows(self) -> None:
        # Legacy segment-prediction shape (filepath/start/stop/prediction).
        rows = [
            {"filepath": "a.wav", "start": 0.0, "stop": 3.0, "prediction": "frog"},
            {"filepath": "a.wav", "start": 3.0, "stop": 6.0, "prediction": "bird"},
        ]
        anns = predictions_to_annotations(rows)
        assert len(anns) == 2
        assert anns[0].start_time == 0.0
        assert anns[0].end_time == 3.0
        assert anns[0].label == "frog"
        assert anns[0].custom_fields["source_file"] == "a.wav"

    def test_alternate_keys_and_confidence(self) -> None:
        rows = [{"start_time": 1.0, "end_time": 2.0, "label": "owl", "confidence": 0.9}]
        anns = predictions_to_annotations(rows)
        assert anns[0].label == "owl"
        assert anns[0].confidence == 0.9

    def test_min_confidence_filters(self) -> None:
        rows = [
            {"start": 0, "stop": 1, "prediction": "a", "confidence": 0.2},
            {"start": 1, "stop": 2, "prediction": "b", "confidence": 0.8},
        ]
        anns = predictions_to_annotations(rows, min_confidence=0.5)
        assert [a.label for a in anns] == ["b"]

    def test_rows_without_confidence_are_kept(self) -> None:
        rows = [{"start": 0, "stop": 1, "prediction": "a"}]
        anns = predictions_to_annotations(rows, min_confidence=0.9)
        assert len(anns) == 1

    def test_exclude_labels(self) -> None:
        rows = [
            {"start": 0, "stop": 1, "prediction": "background"},
            {"start": 1, "stop": 2, "prediction": "frog"},
        ]
        anns = predictions_to_annotations(rows, exclude_labels=["background"])
        assert [a.label for a in anns] == ["frog"]


class TestMultiLabelPredictions:
    def test_joined_labels_become_one_annotation_each(self) -> None:
        rows = [{"start": 0, "stop": 5, "label": "frog;bird", "confidence": 0.9}]
        anns = predictions_to_annotations(rows)
        assert [a.label for a in anns] == ["frog", "bird"]
        assert all(a.start_time == 0 and a.end_time == 5 for a in anns)

    def test_an_empty_prediction_is_skipped(self) -> None:
        rows = [{"start": 0, "stop": 5, "label": "", "confidence": 0.3}]
        assert predictions_to_annotations(rows) == []

    def test_excluded_labels_are_dropped_from_a_joined_prediction(self) -> None:
        rows = [{"start": 0, "stop": 5, "label": "noise;frog"}]
        anns = predictions_to_annotations(rows, exclude_labels=["noise"])
        assert [a.label for a in anns] == ["frog"]

    def test_an_empty_csv_cell_read_by_pandas_is_skipped(self, tmp_path) -> None:
        import pandas as pd

        path = tmp_path / "p.csv"
        path.write_text(
            "filepath,start,stop,prediction,confidence\nx.wav,0,3,,0.3\nx.wav,3,6,frog;bird,0.9\n"
        )
        anns = predictions_to_annotations(pd.read_csv(path).to_dict("records"))
        assert [a.label for a in anns] == ["frog", "bird"]

    def test_each_label_takes_its_own_score(self) -> None:
        rows = [
            {"start": 0, "stop": 5, "label": "frog;bird", "confidence": 0.98,
             "top": "frog:0.980000;bird:0.510000;owl:0.100000"},
        ]  # fmt: skip
        anns = predictions_to_annotations(rows)
        assert [(a.label, a.confidence) for a in anns] == [("frog", 0.98), ("bird", 0.51)]
        # min_confidence applies to each label's own score.
        kept = predictions_to_annotations(rows, min_confidence=0.8)
        assert [a.label for a in kept] == ["frog"]

    def test_json_labels_give_the_scores(self) -> None:
        rows = [
            {"start": 0, "stop": 5, "label": "frog;bird", "confidence": 0.98,
             "labels": [{"label": "frog", "confidence": 0.98},
                        {"label": "bird", "confidence": 0.51}]},
        ]  # fmt: skip
        anns = predictions_to_annotations(rows)
        assert [a.confidence for a in anns] == [0.98, 0.51]

    def test_without_ranked_labels_only_the_first_gets_the_confidence(self) -> None:
        rows = [{"start": 0, "stop": 5, "label": "frog;bird", "confidence": 0.98}]
        anns = predictions_to_annotations(rows)
        assert [a.confidence for a in anns] == [0.98, None]

    def test_a_label_without_its_own_score_is_filtered_by_the_rows(self) -> None:
        rows = [{"start": 0, "stop": 5, "label": "A;B", "confidence": 0.55}]
        assert predictions_to_annotations(rows, min_confidence=0.6) == []

    def test_an_excluded_first_label_does_not_lend_its_score(self) -> None:
        rows = [{"start": 0, "stop": 5, "label": "A;B", "confidence": 0.9, "top": "A:0.9;B:0.2"}]
        anns = predictions_to_annotations(rows, exclude_labels=["A"])
        assert [(a.label, a.confidence) for a in anns] == [("B", 0.2)]
        assert predictions_to_annotations(rows, exclude_labels=["A"], min_confidence=0.5) == []
        bare = [{"start": 0, "stop": 5, "label": "A;B", "confidence": 0.9}]
        anns = predictions_to_annotations(bare, exclude_labels=["A"])
        assert [(a.label, a.confidence) for a in anns] == [("B", None)]
