from fallback_curator.pipeline.normalize import is_low_signal, normalize_text, token_count


def test_normalize_collapses_whitespace_and_case():
    assert normalize_text("  How DO i   Close\tmy Account?  ") == "how do i close my account?"


def test_normalize_collapses_repeated_punctuation_and_chars():
    assert normalize_text("wtf????") == "wtf?"
    assert normalize_text("sooooo confused") == "sooo confused"


def test_normalize_strips_urls_and_html_entities():
    out = normalize_text("check https://example.com/path?a=1 &amp; call us")
    assert "http" not in out
    assert "&amp;" not in out
    assert "&" in out


def test_normalize_is_idempotent():
    t = "Why WAS my Account closed??? see https://x.com"
    assert normalize_text(normalize_text(t)) == normalize_text(t)


def test_short_real_utterances_are_not_low_signal():
    # Spec §43: short utterances ("APR?", "fees", "close account") must
    # remain retrievable, not be filtered out for being short.
    for t in ["apr?", "fees", "close account", "acct closure"]:
        assert not is_low_signal(normalize_text(t)), t


def test_greetings_and_empty_are_low_signal():
    for t in ["hi", "hello there", "ok", "thanks", "", "???"]:
        assert is_low_signal(normalize_text(t)), t


def test_bare_number_is_not_low_signal():
    # A pure number (account number, OTP, zip code) is unclear without
    # context, but it isn't CONTENTLESS the way a greeting is -- is_low_signal
    # only drops genuinely empty/punctuation-only/greeting-only text.
    assert not is_low_signal(normalize_text("12345"))


def test_token_count():
    assert token_count("close my savings account") == 4
    assert token_count("") == 0
