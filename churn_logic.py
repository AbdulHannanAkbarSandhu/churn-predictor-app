"""Pure input-encoding helpers shared by the Streamlit UI and tests."""

from collections.abc import Sequence


def build_input_row(
    *,
    gender: str,
    senior: str,
    partner: str,
    dependents: str,
    tenure: int,
    monthly: float,
    total: float,
    contract: str,
    columns: Sequence[str],
) -> list[list[float]]:
    """Encode one customer using the exact feature order expected by the model."""
    input_dict = {
        "gender": int(gender == "Male"),
        "SeniorCitizen": int(senior == "Yes"),
        "Partner": int(partner == "Yes"),
        "Dependents": int(dependents == "Yes"),
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "PaperlessBilling": 1,
    }
    for column in columns:
        if column.startswith("Contract_"):
            input_dict[column] = int(contract == column.removeprefix("Contract_"))
        else:
            input_dict.setdefault(column, 0)

    missing = [column for column in columns if column not in input_dict]
    if missing:
        raise ValueError(f"Unable to encode model columns: {missing}")
    return [[float(input_dict[column]) for column in columns]]
