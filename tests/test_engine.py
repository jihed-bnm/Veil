from veil import Vault, Veil

TEXT = (
    "Refund Sarah at sarah.martin@gmail.com, IBAN FR76 3000 6000 0112 3456 7890 189. "
    "Her phone: 06 12 34 56 78."
)


def test_redact_hides_everything():
    result = Veil().redact(TEXT)
    assert "sarah.martin@gmail.com" not in result.text
    assert "FR76" not in result.text
    assert "06 12" not in result.text
    assert "<EMAIL_1>" in result.text
    assert "<IBAN_1>" in result.text
    assert "<PHONE_1>" in result.text


def test_round_trip():
    veil = Veil()
    result = veil.redact(TEXT)
    assert veil.restore(result.text, result.vault) == TEXT


def test_same_value_same_placeholder_even_if_formatted_differently():
    veil = Veil()
    result = veil.redact("Call 06 12 34 56 78. Again: 0612345678. Or +33 6 12 34 56 78.")
    assert result.text == "Call <PHONE_1>. Again: <PHONE_1>. Or <PHONE_1>."


def test_different_values_get_different_numbers():
    result = Veil().redact("a@x.com and b@x.com and a@x.com")
    assert result.text == "<EMAIL_1> and <EMAIL_2> and <EMAIL_1>"


def test_iban_beats_phone_and_card_on_overlap():
    result = Veil().redact("IBAN FR76 3000 6000 0112 3456 7890 189")
    assert result.text == "IBAN <IBAN_1>"
    assert [s.label for s in result.spans] == ["IBAN"]


def test_restore_is_forgiving_about_llm_formatting():
    veil = Veil()
    vault = veil.redact("mail me: a@x.com").vault
    for mangled in ["<EMAIL_1>", "<email_1>", "[EMAIL_1]", "< EMAIL 1 >", "EMAIL_1"]:
        assert veil.restore(f"Sent to {mangled}.", vault) == "Sent to a@x.com."


def test_restore_leaves_normal_text_alone():
    veil = Veil()
    vault = veil.redact("mail me: a@x.com").vault
    assert veil.restore("send email 1 more time, see <EMAIL_9>", vault) == (
        "send email 1 more time, see <EMAIL_9>"
    )


def test_messages_share_one_vault():
    veil = Veil()
    messages = [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "My email is a@x.com"},
        {"role": "user", "content": [{"type": "text", "text": "Reply to a@x.com please"}]},
    ]
    redacted, vault = veil.redact_messages(messages)
    assert redacted[1]["content"] == "My email is <EMAIL_1>"
    assert redacted[2]["content"][0]["text"] == "Reply to <EMAIL_1> please"
    assert messages[1]["content"] == "My email is a@x.com"  # input untouched
    assert len(vault) == 1


def test_no_pii_no_change():
    text = "What is the capital of France?"
    result = Veil().redact(text)
    assert result.text == text
    assert len(result.vault) == 0


def test_shared_vault_across_calls():
    veil = Veil()
    vault = Vault()
    veil.redact("first a@x.com", vault)
    assert veil.redact("then a@x.com", vault).text == "then <EMAIL_1>"
