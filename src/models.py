"""Strict input and output models for the assignment's scalar contract."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ScalarType = Literal["string", "number", "integer", "boolean", "null"]
Scalar = str | int | float | bool | None


class StrictModel(BaseModel):
    """Reject extra fields, implicit conversions, and non-finite numbers."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False
    )


def valid_unicode(value: str) -> str:
    """Reject isolated Unicode surrogates that cannot be written as UTF-8."""
    value.encode("utf-8")
    return value


class Parameter(StrictModel):
    """Describe one required scalar argument."""

    type: ScalarType
    description: str | None = None


class ReturnDescription(BaseModel):
    """Preserve return metadata without treating it as an argument schema."""

    model_config = ConfigDict(strict=True, extra="allow")
    type: str = Field(min_length=1)


class FunctionDefinition(StrictModel):
    """Describe a model-selectable function with ordered required arguments."""

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, Parameter]
    returns: ReturnDescription

    @field_validator("name", "description")
    @classmethod
    def check_text(cls, value: str) -> str:
        """Require function text to be representable as UTF-8."""
        return valid_unicode(value)

    @field_validator("parameters")
    @classmethod
    def check_names(cls, value: dict[str, Parameter]) -> dict[str, Parameter]:
        """Check parameter names without imposing identifier-only naming."""
        for name, parameter in value.items():
            valid_unicode(name)
            if parameter.description is not None:
                valid_unicode(parameter.description)
        return value


class Prompt(StrictModel):
    """Keep the original request verbatim."""

    prompt: str

    @field_validator("prompt")
    @classmethod
    def check_text(cls, value: str) -> str:
        """Reject malformed Unicode before loading the model."""
        return valid_unicode(value)


class FunctionCall(StrictModel):
    """Represent the generated object before attaching the source prompt."""

    name: str
    parameters: dict[str, Scalar]


class Result(StrictModel):
    """Represent exactly the three fields required in the output array."""

    prompt: str
    name: str
    parameters: dict[str, Scalar]


def valid_scalar(value: Scalar, expected: ScalarType) -> bool:
    """Check exact scalar types, preserving integers and excluding booleans."""
    if expected == "number":
        return type(value) is int or (
            type(value) is float and math.isfinite(value)
        )
    wanted = {
        "string": str, "integer": int, "boolean": bool, "null": type(None)
    }
    return type(value) is wanted[expected]


def validate_call(
    value: object, definitions: list[FunctionDefinition]
) -> FunctionCall:
    """Validate completed JSON independently against the chosen function."""
    call = FunctionCall.model_validate(value)
    definition = next(
        (item for item in definitions if item.name == call.name), None
    )
    if definition is None:
        raise ValueError(f"Unknown generated function: {call.name!r}")
    if call.parameters.keys() != definition.parameters.keys():
        raise ValueError(f"Incorrect parameters for function {call.name!r}")
    for name, parameter in definition.parameters.items():
        value_scalar = call.parameters[name]
        if not valid_scalar(value_scalar, parameter.type):
            raise ValueError(
                f"Parameter {name!r} must have type {parameter.type}"
            )
        if isinstance(value_scalar, str):
            valid_unicode(value_scalar)
    return call







from pydantic import BaseModel, ConfigDict, Field, field_validator

print("A: до объявления класса")

class User(BaseModel):
    print("B: выполняется тело класса")

    model_config = ConfigDict(strict=True, extra="forbid")
    age: int = Field(ge=18)

    @field_validator("age")
    @classmethod
    def check_age(cls, value: int) -> int:
        print("D: выполняется валидатор", value)
        return value

print("C: класс готов")