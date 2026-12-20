"""Fast run-length encoder.

Reads the only file in /input and writes its encoding to the matching
file in /output: each maximal run of one letter becomes the letter
followed by its full decimal length (aaabbc -> a3b2c1).

Most hidden lines hold around two hundred thousand short runs, so a
Python loop over every run is the slow part.  Instead each block is
packed into one big integer (little-endian, one letter per byte) and
the run boundaries and lengths are worked out for all positions at
once with a handful of big-integer shifts, ANDs and adds, which run
in C.  Blocks are capped at 128 KiB because the byte/integer
conversions get less efficient on very large integers; a run that
crosses a block boundary is held back and merged with the next
block's first run.
"""

import os

# Translate table: 0 stays 0, every other byte becomes 1.
_TO_FLAG = bytes([0] + [1] * 255)
_IDENTITY = bytes(range(256))
_BLOCK = 131072


def encode_block(data):
    """Encode one block; runs are not merged across block edges."""
    n = len(data)
    packed = int.from_bytes(data, "little")

    # Byte i of diff is data[i] ^ data[i+1], so it is 0 exactly where
    # a run continues and non-zero at the last letter of a run (the
    # final byte is the last letter itself, also non-zero).
    diff = (packed ^ (packed >> 8)).to_bytes(n, "little")
    if b"\x00" not in diff:
        # No repeats at all: every count is 1, just interleave.
        out = bytearray(2 * n)
        out[0::2] = data
        out[1::2] = b"1" * n
        return bytes(out)

    # ends has a 1 byte at each run end and 0 elsewhere; repeat has
    # a 1 byte wherever a letter equals the one before it.
    ends = int.from_bytes(diff.translate(_TO_FLAG), "little")
    ones = int.from_bytes(b"\x01" * n, "little")
    repeat = ((~ends) << 8) & ones

    # capped[k] would hold, per byte, min(consecutive repeats ending
    # at that position, k).  Only k = 2, 4, 8 are built, by doubling:
    # pair4 has a 1 byte where the last 4 letters are all repeats,
    # and so on.  capped8 at a run end is the run length minus one,
    # capped at 8, which is all a single digit needs.
    pair2 = repeat & (repeat << 8)
    capped = repeat + pair2
    long_ends = 0
    if pair2:
        pair4 = pair2 & (pair2 << 16)
        capped += (capped << 16) & (pair2 * 255)
        if pair4:
            pair8 = pair4 & (pair4 << 32)
            capped += (capped << 32) & (pair4 * 255)
            if pair8:
                # A run of 10 or more needs a multi-digit count.
                # Mark its end with a sentinel digit byte (1) for
                # now and fill in the real count below.
                long_ends = (pair8 & (repeat << 64)) & ends

    # Keep only the run-end letters and their digit bytes; every
    # other position becomes a zero byte in both streams.
    end_mask = ends * 255
    letters = (packed & end_mask).to_bytes(n, "little")
    digits = ((capped + ends * 49) & end_mask)
    if long_ends:
        digits = (digits & ~(long_ends * 255)) | long_ends
    digits = digits.to_bytes(n, "little")

    # Interleave letter/digit pairs and delete the zero bytes,
    # leaving exactly one pair per run.
    out = bytearray(2 * n)
    out[0::2] = letters
    out[1::2] = digits
    result = bytes(out).translate(_IDENTITY, delete=b"\x00")

    if long_ends:
        # The counts of the long runs, in order: a run of length L
        # is a stretch of L-1 zero bytes in diff, so look for zero
        # stretches of at least 9.
        counts = []
        nine_zeros = b"\x00" * 9
        pos = diff.find(nine_zeros)
        while pos >= 0:
            end = pos + 9
            while diff[end:end + 4096] == b"\x00" * 4096:
                end += 4096
            while end < n and diff[end] == 0:
                end += 1
            counts.append(str(end - pos + 1).encode())
            pos = diff.find(nine_zeros, end)
        # Swap each sentinel byte for its count.
        pieces = result.split(b"\x01")
        merged = [pieces[0]]
        for count, piece in zip(counts, pieces[1:]):
            merged.append(count)
            merged.append(piece)
        result = b"".join(merged)
    return result


def encode(data):
    """Encode a whole line of lowercase letters."""
    if not data:
        return b""
    if data == data[:1] * len(data):
        # One single run (also covers the one-letter line).
        return data[:1] + str(len(data)).encode()
    if len(data) <= _BLOCK:
        return encode_block(data)

    # Encode block by block, holding back each block's last run in
    # case the next block starts with the same letter.
    pieces = []
    held_letter = None
    held_count = 0
    for start in range(0, len(data), _BLOCK):
        block = data[start:start + _BLOCK]
        encoded = encode_block(block)

        # Length of the block's first run, from its first piece.
        i = 1
        while i < len(encoded) and 48 <= encoded[i] <= 57:
            i += 1
        if held_letter is not None and held_letter == block[0]:
            held_count += int(encoded[1:i])
            encoded = encoded[i:]
            if not encoded:
                continue  # whole block was one continuing run
            pieces.append(bytes((held_letter,))
                          + str(held_count).encode())
            held_letter = None
        elif held_letter is not None:
            pieces.append(bytes((held_letter,))
                          + str(held_count).encode())
            held_letter = None

        # Split off the block's last piece and hold it back.
        j = len(encoded)
        while 48 <= encoded[j - 1] <= 57:
            j -= 1
        held_letter = encoded[j - 1]
        held_count = int(encoded[j:])
        pieces.append(encoded[:j - 1])

    pieces.append(bytes((held_letter,)) + str(held_count).encode())
    return b"".join(pieces)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        data = handle.read()
    # Strip the line ending (LF, CRLF or none) before encoding.
    if data.endswith(b"\n"):
        data = data[:-1]
    if data.endswith(b"\r"):
        data = data[:-1]
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "wb") as handle:
        handle.write(encode(data) + b"\n")


if __name__ == "__main__":
    main()
