"""Authenticate recorded text bytes across LF/CRLF checkout conversions only."""

import hashlib


def text_hash_matches(data, expected):
    """Keep the recorded digest authoritative; never normalise substantive content."""
    lf = data.replace(b'\r\n', b'\n')
    return any(hashlib.sha256(candidate).hexdigest() == expected
               for candidate in (data, lf, lf.replace(b'\n', b'\r\n')))
