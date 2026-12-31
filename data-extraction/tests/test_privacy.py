from data_extraction.privacy import is_luhn_valid, redact_sensitive_text


def test_luhn_detection() -> None:
    assert is_luhn_valid("4111111111111111") is True
    assert is_luhn_valid("4111111111111112") is False
    assert is_luhn_valid("12345") is False


def test_redact_sensitive_identifiers() -> None:
    sample = (
        "Card: 4111 1111 1111 1111, CVV: 123, OTP 654321, "
        "PAN ABCDE1234F, Aadhaar 2345 6789 0123, Annual Fee ₹2,500 + GST."
    )
    cleaned = redact_sensitive_text(sample)
    assert "4111 1111 1111 1111" not in cleaned
    assert "[REDACTED_CARD_NUMBER]" in cleaned
    assert "123" not in cleaned or "CVV: [REDACTED]" in cleaned
    assert "654321" not in cleaned
    assert "ABCDE1234F" not in cleaned
    assert "[REDACTED_PAN]" in cleaned
    assert "2345 6789 0123" not in cleaned
    assert "[REDACTED_AADHAAR]" in cleaned
    assert "₹2,500 + GST" in cleaned
