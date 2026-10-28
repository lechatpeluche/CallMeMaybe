"""Pydantic models for the two input files and the output records."""

from typing import Any, Literal

from pydantic import BaseModel

ScalarType = Literal["string", "number", "integer", "boolean", "null"]
Scalar = str | int | float | bool | None


class Parameter(BaseModel):
    """One required argument of a function; only scalar types are supported."""

    type: ScalarType


class FunctionDefinition(BaseModel):
    """One entry of ``functions_definition.json``."""

    name: str
    description: str
    parameters: dict[str, Parameter]
    returns: dict[str, Any]


class Prompt(BaseModel):
    """One entry of ``function_calling_tests.json``."""

    prompt: str


class Result(BaseModel):
    """One entry of the output file: the prompt and the generated call."""

    prompt: str
    name: str
    parameters: dict[str, Scalar]
