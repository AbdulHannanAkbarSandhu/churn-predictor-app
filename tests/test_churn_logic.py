import unittest

from churn_logic import build_input_row


class ChurnLogicTests(unittest.TestCase):
    COLUMNS = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "PaperlessBilling",
        "Contract_Month-to-month",
        "Contract_One year",
        "Contract_Two year",
    ]

    def test_encoding_preserves_model_column_order(self):
        row = build_input_row(
            gender="Female",
            senior="Yes",
            partner="No",
            dependents="Yes",
            tenure=12,
            monthly=70.5,
            total=846.0,
            contract="One year",
            columns=self.COLUMNS,
        )
        self.assertEqual(row, [[0.0, 1.0, 0.0, 1.0, 12.0, 70.5, 846.0, 1.0, 0.0, 1.0, 0.0]])

    def test_unknown_contract_is_encoded_as_no_contract_option(self):
        row = build_input_row(
            gender="Male",
            senior="No",
            partner="Yes",
            dependents="No",
            tenure=1,
            monthly=10.0,
            total=10.0,
            contract="Unsupported",
            columns=self.COLUMNS,
        )
        self.assertEqual(row[0][8:], [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
