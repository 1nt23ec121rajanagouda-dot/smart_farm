from datetime import datetime, timezone
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

W = [
    410,
    435,
    460,
    485,
    510,
    535,
    560,
    585,
    610,
    645,
    680,
    705,
    730,
    760,
    810,
    860,
    900,
    940,
]
BANDS = [str(w) for w in W]
C, Y = "Control", "Water-Deficit"
Source = Literal["simulation", "dataset", "live_rover"]
ID = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[\w .:@-]+$")]
Unit = Annotated[float, Field(ge=0, le=1)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def spectrum(x):
    if set(x) != set(BANDS) or not np.isfinite(list(x.values())).all():
        raise ValueError("Expected 18 finite AS7265x channels")
    return x


class Sample(Schema):
    sample_id: ID
    plant_id: ID
    timestamp: datetime
    field_id: ID
    zone_id: ID
    rover_id: ID = "ROVER-01"
    sensor_id: ID = "AS7265x-01"
    gps_fix: bool = False
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    measurement_type: Literal["raw_counts", "reflectance"]
    spectral_data: dict[str, float]
    sensor_gain: float = Field(16, gt=0)
    integration_time_ms: float = Field(100, gt=0)
    averaged_readings: int = Field(1, ge=1)
    calibration_id: ID | None = None
    data_source: Source = "live_rover"

    @model_validator(mode="after")
    def validate_sample(self):
        if self.data_source != "dataset" or set(self.spectral_data) != set(BANDS[:-1]):
            spectrum(self.spectral_data)
        vals = list(self.spectral_data.values())
        if min(vals) < 0 or (
            self.measurement_type == "raw_counts" and max(vals) >= 65535
        ):
            raise ValueError("Negative or saturated reading")
        if self.measurement_type == "reflectance" and max(vals) > 1:
            raise ValueError("Reflectance must be a fraction")
        if self.timestamp.tzinfo is None:
            raise ValueError("Supply timestamp with UTC offset")
        self.timestamp = self.timestamp.astimezone(timezone.utc)
        if self.gps_fix and None in (self.latitude, self.longitude):
            raise ValueError("GPS fix requires both coordinates")
        if not self.gps_fix:
            self.latitude = self.longitude = None
        return self


class Cal(Schema):
    calibration_id: ID
    sensor_id: ID
    sensor_gain: float = Field(gt=0)
    integration_time_ms: float = Field(gt=0)
    dark_reference: dict[str, float]
    white_reference: dict[str, float]

    @model_validator(mode="after")
    def check(self):
        spectrum(self.dark_reference)
        spectrum(self.white_reference)
        if any(
            not 0 <= self.dark_reference[k] < self.white_reference[k] < 65535
            for k in BANDS
        ):
            raise ValueError("Invalid calibration references")
        return self


class Verify(Schema):
    verified_condition: Literal["Control", "Water-Deficit"]
    verification_method: Literal[
        "field observation",
        "water treatment log",
        "laboratory measurement",
        "dataset label",
    ]
    verified_by: ID
    notes: str = Field("", max_length=2000)


class Sim(Schema):
    count: int = Field(1, ge=1, le=2000)
    seed: int = Field(42, ge=0, le=2**31)
    stress: Unit = 0.4
    noise: float = Field(0.018, ge=0, le=0.2)
    gps_failure: Unit = 0.04
    invalid: Unit = 0
    missing: Unit = 0
    disconnect: Unit = 0
    zones: int = Field(4, ge=1, le=40)
    width_m: float = Field(90, gt=0, le=5000)
    height_m: float = Field(55, gt=0, le=5000)
    interval: float = Field(5, ge=0.5, le=86400)
    field_id: ID = "North field"


class Learn(Schema):
    initial: Unit = 0.5
    minimum: int = Field(30, ge=8)
    per_class: int = Field(4, ge=2)
    low: Unit = 0.05
    high: Unit = 0.95
    step: float = Field(0.01, ge=0.005, le=0.3)
    objective: Literal["f2", "accuracy", "recall", "precision", "f1"] = "f2"
    precision: Unit = 0.60
    accuracy: Unit = 0.60
    max_change: Unit = 0.35
    interval: int = Field(3600, ge=30)
    automatic: bool = False

    @model_validator(mode="after")
    def bounds(self):
        if self.low >= self.high:
            raise ValueError("Invalid candidate bounds")
        return self


class Train(Schema):
    dataset_id: ID
    seed: int = Field(42, ge=0, le=2**31)
    trees: int = Field(60, ge=5, le=400)
    depth: int = Field(4, ge=1, le=15)
    learning_rate: float = Field(0.08, gt=0, le=1)
    svm_c: float = Field(1, gt=0, le=1000)
    smooth: bool = True
    selected: int = Field(17, ge=1, le=20)


class Heart(Schema):
    rover_id: ID
    firmware_version: ID
    sensor_status: ID
    gps_status: ID
    battery_voltage: float | None = Field(None, ge=0, le=100)
