"""Minimal zero-dependency ISO/IEC 18004 QR Code (Byte mode, ECC Level L, Versions 1..6) SVG generator.

Supports up to 134 UTF-8 bytes — plenty for LAN/HTTPS phone camera URLs such as
`https://192.168.1.42:8766/phone`. Verified via OpenCV `cv2.QRCodeDetector`.
"""

from __future__ import annotations

# (version, total_codewords, data_codewords_L, ec_per_block_L, num_blocks_L, alignment_centers)
_VERSION_SPECS: tuple[tuple[int, int, int, int, int, tuple[int, ...]], ...] = (
    (1, 26, 19, 7, 1, ()),
    (2, 44, 34, 10, 1, (6, 18)),
    (3, 70, 55, 15, 1, (6, 22)),
    (4, 100, 80, 20, 1, (6, 26)),
    (5, 134, 108, 26, 1, (6, 30)),
    (6, 172, 136, 18, 2, (6, 34)),
)


def _gf_mul(x: int, y: int) -> int:
    r = 0
    while y:
        if y & 1:
            r ^= x
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
        y >>= 1
    return r


def _rs_generator(degree: int) -> list[int]:
    poly = [1]
    root = 1
    for _ in range(degree):
        nxt = [0] * (len(poly) + 1)
        for i, c in enumerate(poly):
            nxt[i] ^= c
            nxt[i + 1] ^= _gf_mul(c, root)
        poly = nxt
        root = _gf_mul(root, 2)
    return poly


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator(ec_len)
    rem = [0] * ec_len
    for b in data:
        factor = b ^ rem.pop(0)
        rem.append(0)
        if factor:
            for i in range(ec_len):
                rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def _format_bits(mask: int) -> int:
    # ECC Level L = 01 (2 bits) + mask (3 bits) = 5-bit data
    data = (0b01 << 3) | mask
    rem = data << 10
    for i in range(14, 9, -1):
        if (rem >> i) & 1:
            rem ^= 0b10100110111 << (i - 10)
    return ((data << 10) | rem) ^ 0b101010000010010


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode `text` into a 2D boolean QR module matrix (True = dark module)."""
    payload = text.encode("utf-8")
    spec = None
    for s in _VERSION_SPECS:
        # Byte mode overhead: 4-bit mode + 8-bit length + up to 4-bit terminator = 2 bytes max
        if len(payload) + 2 <= s[2]:
            spec = s
            break
    if spec is None:
        raise ValueError(f"QR payload too long ({len(payload)} bytes > 134)")

    ver, _total_cw, data_cw, ec_per_blk, n_blks, align_pos = spec
    size = 17 + 4 * ver

    # 1. Build bit stream: mode 0100 (Byte) + 8-bit count + payload bytes + terminator + pad bytes
    bits: list[int] = [0, 1, 0, 0]
    for sh in range(7, -1, -1):
        bits.append((len(payload) >> sh) & 1)
    for b in payload:
        for sh in range(7, -1, -1):
            bits.append((b >> sh) & 1)
    cap_bits = data_cw * 8
    bits.extend([0] * min(4, cap_bits - len(bits)))
    while len(bits) % 8 != 0:
        bits.append(0)
    codewords = [
        sum(bits[i + k] << (7 - k) for k in range(8)) for i in range(0, len(bits), 8)
    ]
    pad_seq = (0xEC, 0x11)
    pi = 0
    while len(codewords) < data_cw:
        codewords.append(pad_seq[pi & 1])
        pi += 1

    # 2. Reed-Solomon ECC & block interleaving
    blk_sz = data_cw // n_blks
    data_blocks = [codewords[i * blk_sz : (i + 1) * blk_sz] for i in range(n_blks)]
    ec_blocks = [_rs_remainder(blk, ec_per_blk) for blk in data_blocks]
    stream: list[int] = []
    for i in range(blk_sz):
        for blk in data_blocks:
            stream.append(blk[i])
    for i in range(ec_per_blk):
        for ec in ec_blocks:
            stream.append(ec[i])

    # 3. Place function patterns (finders, timing, alignment, reserved format areas)
    mat: list[list[bool]] = [[False] * size for _ in range(size)]
    is_func: list[list[bool]] = [[False] * size for _ in range(size)]

    def set_fn(r: int, c: int, val: bool):
        if 0 <= r < size and 0 <= c < size:
            mat[r][c] = val
            is_func[r][c] = True

    def draw_finder(r0: int, c0: int):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    set_fn(r, c, in_outer and (on_border or in_core))

    draw_finder(0, 0)
    draw_finder(0, size - 7)
    draw_finder(size - 7, 0)

    for i in range(8, size - 8):
        set_fn(6, i, (i % 2) == 0)
        set_fn(i, 6, (i % 2) == 0)

    for ar in align_pos:
        for ac in align_pos:
            if is_func[ar][ac]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    set_fn(ar + dr, ac + dc, max(abs(dr), abs(dc)) != 1)

    # Reserve format info cells + fixed dark module
    for i in range(9):
        if i != 6:
            is_func[8][i] = True
            is_func[i][8] = True
    for i in range(8):
        is_func[8][size - 1 - i] = True
        is_func[size - 1 - i][8] = True
    set_fn(size - 8, 8, True)

    # 4. Zig-zag place data + EC bits
    all_bits = [(b >> sh) & 1 for b in stream for sh in range(7, -1, -1)]
    bit_i = 0
    upward = True
    col = size - 1
    while col >= 1:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r][c]:
                    mat[r][c] = bool(all_bits[bit_i]) if bit_i < len(all_bits) else False
                    bit_i += 1
        upward = not upward
        col -= 2

    # 5. Apply Mask 0 ((r + c) % 2 == 0) & write format bits (clean, standard, fast)
    mask_id = 0
    for r in range(size):
        for c in range(size):
            if not is_func[r][c] and ((r + c) % 2 == 0):
                mat[r][c] = not mat[r][c]

    fb = _format_bits(mask_id)
    # Copy 1 around top-left finder
    for i in range(6):
        mat[8][i] = bool((fb >> (14 - i)) & 1)
    mat[8][7] = bool((fb >> 8) & 1)
    mat[8][8] = bool((fb >> 7) & 1)
    mat[7][8] = bool((fb >> 6) & 1)
    for i in range(6):
        mat[5 - i][8] = bool((fb >> (5 - i)) & 1)
    # Copy 2 near top-right & bottom-left finders
    for i in range(8):
        mat[8][size - 1 - i] = bool((fb >> i) & 1)
    for i in range(7):
        mat[size - 7 + i][8] = bool((fb >> (14 - i)) & 1)

    return mat


def qr_svg(text: str, quiet: int = 3, dark: str = "#141414", light: str = "#FFFDF7") -> str:
    """Return a crisp, self-contained inline SVG string for `text`."""
    mat = encode_qr_matrix(text)
    n = len(mat)
    total = n + quiet * 2
    rects = []
    for r, row in enumerate(mat):
        for c, val in enumerate(row):
            if val:
                rects.append(f'<rect x="{c + quiet}" y="{r + quiet}" width="1" height="1"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'shape-rendering="crispEdges" role="img" aria-label="QR Code">'
        f'<rect width="{total}" height="{total}" fill="{light}"/>'
        f'<g fill="{dark}">{"".join(rects)}</g></svg>'
    )
