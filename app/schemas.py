from pydantic import BaseModel, ConfigDict, Field, field_validator


class PropertyInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    area_type: str = Field(
        ...,
        min_length=1,
        max_length=100,
        examples=["Super built-up Area"],
    )
    location: str = Field(
        ...,
        min_length=1,
        max_length=150,
        examples=["Whitefield"],
    )
    total_sqft: float = Field(
        ...,
        gt=0,
        le=100_000,
        examples=[1250.0],
    )
    bhk: int = Field(
        ...,
        ge=1,
        le=20,
        examples=[3],
    )
    bath: float = Field(
        ...,
        ge=0,
        le=20,
        examples=[2.0],
    )
    balcony: float = Field(
        default=0.0,
        ge=0,
        le=10,
        examples=[1.0],
    )

    @field_validator("area_type", "location")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be empty")
        return value


class PredictionResponse(BaseModel):
    predicted_price_lakhs: float = Field(..., description="Estimated property price in INR lakhs")
    location_used: str = Field(..., description="Location bucket passed into the model")
    location_was_known: bool = Field(..., description="True if location matched training vocabulary")
    model_name: str
    sklearn_version: str | None = None