"""Unit tests for the pure utility functions in annotated_glass.utils."""

import pytest
from PIL import Image

from annotated_glass.utils import draw_annotations, extract_json


# ---------------------------------------------------------------------------
# extract_json
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_direct_valid_json(self):
        text = '{"objects": [{"label": "cat", "bbox": [0.1, 0.2, 0.5, 0.6]}]}'
        result = extract_json(text)
        assert result == {"objects": [{"label": "cat", "bbox": [0.1, 0.2, 0.5, 0.6]}]}

    def test_empty_objects(self):
        text = '{"objects": []}'
        assert extract_json(text) == {"objects": []}

    def test_markdown_fenced_block(self):
        text = "Here is the result:\n```json\n{\"objects\": []}\n```"
        assert extract_json(text) == {"objects": []}

    def test_markdown_fenced_block_no_language_tag(self):
        text = "```\n{\"objects\": [{\"label\": \"dog\", \"bbox\": [0, 0, 1, 1]}]}\n```"
        result = extract_json(text)
        assert result["objects"][0]["label"] == "dog"

    def test_json_embedded_in_prose(self):
        text = 'Sure! Here is the output: {"objects": [{"label": "tree", "bbox": [0.2, 0.3, 0.8, 0.9]}]}'
        result = extract_json(text)
        assert result["objects"][0]["label"] == "tree"

    def test_invalid_text_returns_empty(self):
        assert extract_json("not valid json at all") == {"objects": []}

    def test_empty_string_returns_empty(self):
        assert extract_json("") == {"objects": []}

    def test_whitespace_only_returns_empty(self):
        assert extract_json("   \n  ") == {"objects": []}

    def test_multiple_objects(self):
        text = '{"objects": [{"label": "a", "bbox": [0,0,0.5,0.5]}, {"label": "b", "bbox": [0.5,0.5,1,1]}]}'
        result = extract_json(text)
        assert len(result["objects"]) == 2


# ---------------------------------------------------------------------------
# draw_annotations
# ---------------------------------------------------------------------------

class TestDrawAnnotations:
    def _blank_image(self, w: int = 200, h: int = 200) -> Image.Image:
        return Image.new("RGB", (w, h), color=(128, 128, 128))

    def test_no_objects_returns_image_unchanged_size(self):
        img = self._blank_image()
        result = draw_annotations(img, [])
        assert result.size == (200, 200)

    def test_single_object_normalised_coords(self):
        img = self._blank_image()
        objects = [{"label": "cat", "bbox": [0.1, 0.1, 0.9, 0.9]}]
        result = draw_annotations(img.copy(), objects)
        # Should return a PIL Image without raising
        assert isinstance(result, Image.Image)

    def test_pixel_coords_are_normalised_automatically(self):
        """If coordinates are >1 treat them as pixel values and normalise."""
        img = self._blank_image(100, 100)
        objects = [{"label": "car", "bbox": [10, 20, 80, 90]}]
        # Should not raise
        result = draw_annotations(img.copy(), objects)
        assert isinstance(result, Image.Image)

    def test_missing_bbox_is_skipped(self):
        img = self._blank_image()
        objects = [{"label": "unknown"}]
        result = draw_annotations(img.copy(), objects)
        assert isinstance(result, Image.Image)

    def test_wrong_length_bbox_is_skipped(self):
        img = self._blank_image()
        objects = [{"label": "x", "bbox": [0.1, 0.2]}]
        result = draw_annotations(img.copy(), objects)
        assert isinstance(result, Image.Image)

    def test_many_objects_cycle_colours(self):
        img = self._blank_image(400, 400)
        objects = [
            {"label": f"obj{i}", "bbox": [0.0, 0.0, 0.1, 0.1]}
            for i in range(20)
        ]
        result = draw_annotations(img.copy(), objects)
        assert isinstance(result, Image.Image)

    def test_empty_label_draws_box_only(self):
        img = self._blank_image()
        objects = [{"label": "", "bbox": [0.1, 0.1, 0.5, 0.5]}]
        result = draw_annotations(img.copy(), objects)
        assert isinstance(result, Image.Image)
