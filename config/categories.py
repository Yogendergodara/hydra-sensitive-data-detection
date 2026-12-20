"""
Sensitive information categories and their entity labels.
7 categories: PII, PCI, PHI, Finance, Conditional, Secrets, Custom.
"""

from typing import Dict, List

# Category ID to display name
CATEGORY_NAMES: Dict[str, str] = {
    "pii": "PII (Personally Identifiable Information)",
    "pci": "PCI (Payment Card Industry)",
    "phi": "PHI (Protected Health Information)",
    "finance": "Finance",
    "conditional": "Conditional",
    "secrets": "Secrets",
    "custom": "Custom (user-defined entities)",
}

# Entity labels per category (can be extended via config/upload).
# Uppercase = canonical; snake_case = from balanced/naamapadam datasets.
CATEGORY_ENTITIES: Dict[str, List[str]] = {
    "pii": [
        "PERSON", "NAME", "EMAIL", "PHONE", "ADDRESS", "SSN", "DATE_OF_BIRTH",
        "NATIONAL_ID", "PASSPORT", "DRIVERS_LICENSE", "IP_ADDRESS", "USER_ID",
        "name", "email", "phone", "date_of_birth", "physical_address",
        "aadhaar_number", "pan_number", "india_passport_number", "ration_card_number",
    ],
    "pci": [
        "CREDIT_CARD", "CARD_NUMBER", "CVV", "EXPIRY_DATE", "CARDHOLDER_NAME",
        "TRACK_DATA", "PIN", "BANK_ACCOUNT",
        "upi_id", "upi_transaction_id", "cardholder_name", "card_expiry_month",
        "card_expiry_year", "primary_account_number", "card_expiry_date", "cvv",
    ],
    "phi": [
        "PATIENT_NAME", "MEDICAL_RECORD_NUMBER", "HEALTH_PLAN_ID", "DATE_OF_SERVICE",
        "DIAGNOSIS", "MEDICATION", "LAB_RESULT", "PROVIDER_NAME", "FACILITY",
        "abha_number", "abha_address", "state_health_id", "pmjay_id",
        "health_plan_beneficiary_id", "medical_record_number", "diagnosis",
        "icd_10_cm", "medication_name",
    ],
    "finance": [
        "SALARY", "TAX_ID", "INVOICE_NUMBER", "ACCOUNT_NUMBER", "ROUTING_NUMBER",
        "TRANSACTION_AMOUNT", "IBAN", "SWIFT", "CREDIT_SCORE",
        "bank_account_number", "ifsc_code", "transaction_id", "gstin", "tan_number",
        "pan_number", "cin", "udyam_number", "indian_bank_account_number", "micr_code",
    ],
    "conditional": [
        "CONFIDENTIAL", "INTERNAL", "RESTRICTED", "CLASSIFIED", "PROPRIETARY",
    ],
    "secrets": [
        "API_KEY", "PASSWORD", "SECRET_KEY", "TOKEN", "PRIVATE_KEY",
        "CONNECTION_STRING", "AUTH_HEADER",
        "password", "connection_string", "connection_string_password",
        "aws_access_key_id", "aws_secret_access_key", "api_key", "secret_key", "token",
    ],
    "custom": [
        "CUSTOM", "CUSTOM_ENTITY", "OTHER",
    ],
}

# All category IDs (order preserved for head indexing)
CATEGORY_IDS: List[str] = ["pii", "pci", "phi", "finance", "conditional", "secrets", "custom"]


def get_entity_to_category() -> Dict[str, str]:
    """Map each entity label to its category."""
    out: Dict[str, str] = {}
    for cat_id, labels in CATEGORY_ENTITIES.items():
        for label in labels:
            out[label] = cat_id
    return out


def get_all_entities() -> List[str]:
    """Flat list of all entity labels across categories."""
    entities = []
    for cat_id in CATEGORY_IDS:
        entities.extend(CATEGORY_ENTITIES[cat_id])
    return entities
