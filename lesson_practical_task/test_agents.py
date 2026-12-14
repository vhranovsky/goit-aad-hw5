# КРОК 10. Тести
import pytest, json, os, sys

# Додаємо поточну директорію (щоб імпорти працювали, якщо потрібно)
sys.path.insert(0, ".")

from pydantic import BaseModel, Field, field_validator
from typing import Optional

# ── Повторюємо Pydantic-схеми (pytest запускається окремим процесом) ──
class CalcInput(BaseModel):
    expression: str = Field(..., min_length=1, max_length=200)
    @field_validator("expression")
    @classmethod
    def validate_expression(cls, v):
        allowed = set("0123456789+-*/().eE^ ,")
        if not all(ch in allowed for ch in v):
            raise ValueError(f"Неприпустимі символи: {v}")
        return v.strip()

class WikiInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    lang: str = Field(default="uk")
    @field_validator("lang")
    @classmethod
    def validate_lang(cls, v):
        if v not in ("uk", "en", "de", "fr", "es"):
            raise ValueError(f"Непідтримувана мова: {v}")
        return v

class HttpInput(BaseModel):
    url: str = Field(...)
    timeout_sec: int = Field(default=10, ge=1, le=30)
    @field_validator("url")
    @classmethod
    def validate_url(cls, v):
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL повинен починатися з http:// або https://")
        return v

class FileWriteInput(BaseModel):
    path: str = Field(...)
    content: str = Field(..., max_length=10000)
    @field_validator("path")
    @classmethod
    def validate_path(cls, v):
        if ".." in v or v.startswith("/"):
            raise ValueError("Небезпечний шлях")
        return v

# ══════════════════════════════════════════════
# Тести валідації Pydantic-схем (без API)
# ══════════════════════════════════════════════
class TestPydanticSchemas:
    def test_calc_input_valid(self):
        inp = CalcInput(expression="2 + 2")
        assert inp.expression == "2 + 2"

    def test_calc_input_invalid_chars(self):
        with pytest.raises(Exception):
            CalcInput(expression="import os; os.system('rm -rf /')")

    def test_wiki_input_valid(self):
        inp = WikiInput(query="Python", lang="uk")
        assert inp.lang == "uk"

    def test_wiki_input_invalid_lang(self):
        with pytest.raises(Exception):
            WikiInput(query="test", lang="xx")

    def test_file_write_path_traversal(self):
        with pytest.raises(Exception):
            FileWriteInput(path="../etc/passwd", content="hack")

    def test_file_write_absolute_path(self):
        with pytest.raises(Exception):
            FileWriteInput(path="/etc/passwd", content="hack")

    def test_http_input_no_scheme(self):
        with pytest.raises(Exception):
            HttpInput(url="example.com")

    def test_http_input_valid(self):
        inp = HttpInput(url="<https://example.com>")
        assert inp.url == "<https://example.com>"

    def test_file_write_valid(self):
        inp = FileWriteInput(path="output/report.txt", content="Hello")
        assert inp.path == "output/report.txt"

# !pytest test_agents.py -v --tb=short
