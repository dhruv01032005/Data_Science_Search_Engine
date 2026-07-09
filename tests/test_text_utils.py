"""Tests for src.search_engine.text_utils."""

from __future__ import annotations

import pytest

from src.search_engine.text_utils import tokenize


class TestTokenize:
    def test_basic_sentence(self):
        assert tokenize("Hello World") == ["hello", "world"]

    def test_lowercases_output(self):
        assert tokenize("UPPER Case MiXeD") == ["upper", "case", "mixed"]

    def test_strips_punctuation(self):
        assert tokenize("hello, world! foo-bar.") == ["hello", "world", "foo", "bar"]

    def test_strips_numbers(self):
        assert tokenize("price is 100 dollars") == ["price", "is", "dollars"]

    def test_empty_string(self):
        assert tokenize("") == []

    def test_only_numbers_and_symbols(self):
        assert tokenize("123 !@# $$$") == []

    def test_mixed_alphanumeric(self):
        assert tokenize("hello123world") == ["hello", "world"]

    def test_unicode_non_ascii_stripped(self):
        assert tokenize("café résumé naïve") == ["caf", "r", "sum", "na", "ve"]

    def test_whitespace_variants(self):
        assert tokenize("  spaced\tout\nnewline  ") == ["spaced", "out", "newline"]

    def test_single_character_tokens(self):
        assert tokenize("I a") == ["i", "a"]

    def test_returns_list_of_strings(self):
        result = tokenize("test input")
        assert isinstance(result, list)
        assert all(isinstance(t, str) for t in result)
