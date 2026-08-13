"""Request and response models for the prediction API."""

from pydantic import BaseModel, ConfigDict, Field

# The example below is the first row of the public creditcard.csv, which makes
# the Swagger "Try it out" button usable without hunting for a sample.
_EXAMPLE_TRANSACTION = {
    "V1": -1.36,
    "V2": -0.07,
    "V3": 2.54,
    "V4": 1.38,
    "V5": -0.34,
    "V6": 0.46,
    "V7": 0.24,
    "V8": 0.10,
    "V9": 0.36,
    "V10": 0.09,
    "V11": -0.55,
    "V12": -0.62,
    "V13": -0.99,
    "V14": -0.31,
    "V15": 1.47,
    "V16": -0.47,
    "V17": 0.21,
    "V18": 0.03,
    "V19": 0.40,
    "V20": 0.25,
    "V21": -0.02,
    "V22": 0.28,
    "V23": -0.11,
    "V24": 0.07,
    "V25": 0.13,
    "V26": -0.19,
    "V27": 0.13,
    "V28": -0.02,
    "Amount": 149.62,
    "Time": 0.0,
}


class TransactionRecord(BaseModel):
    """One transaction: the 28 PCA components plus Amount and Time."""

    model_config = ConfigDict(json_schema_extra={"example": _EXAMPLE_TRANSACTION})

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount")
    Time: float = Field(..., ge=0, description="Seconds since the first transaction in the dataset")


class PredictRequest(BaseModel):
    """A batch of transactions to score."""

    transactions: list[TransactionRecord] = Field(
        ..., min_length=1, max_length=1000, description="Transactions to score"
    )
    threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Overrides the server's default threshold"
    )


class PredictionResult(BaseModel):
    """Score for a single transaction, in the order it was submitted."""

    transaction_index: int
    fraud_probability: float
    is_fraud: bool
    threshold_used: float


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    results: list[PredictionResult]


class ModelInfo(BaseModel):
    """Which model the service is currently serving."""

    name: str
    version: str
    uri: str
    threshold: float
