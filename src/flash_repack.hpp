#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// Exact rearrangement of complete little-endian GGUF matrices for
// flash_repack.comp. Both planes depend on the original row count, so
// partial projections must be packed as separate matrices.
namespace flash_repack {
static_assert(std::endian::native == std::endian::little);
constexpr int q8_0 = 8, q6_k = 14;

inline std::size_t size_bytes(int type, std::uint32_t cols, std::uint32_t rows) {
    if (!cols || !rows || (type != q8_0 && type != q6_k)) return 0;
    const unsigned block = type == q8_0 ? 32 : 256;
    if (cols % block) return 0;
    const std::uint64_t count = std::uint64_t(cols / block) * rows;
    const unsigned bytes = type == q8_0 ? 34 : 210;
    // Keep shader indices and byte offsets in the 32-bit range.
    return count <= UINT32_MAX / bytes ? std::size_t(count * bytes) : 0;
}

namespace detail {
inline void pack8(std::uint8_t *dst, const std::uint8_t *src,
                  std::size_t cols, std::size_t rows) {
    const std::size_t chunks = cols / 512, tail = cols % 512;
    auto *scales = dst + cols * rows;
    auto *last_codes = dst + chunks * rows * 512;
    auto *last_scales = scales + chunks * rows * 32;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < chunks; ++b, src += 16 * 34) {
            // Lane l consumes four consecutive signed bytes from each
            // 128-column strip. Coalesce its four dwords into one uvec4.
            const std::size_t chunk = r * chunks + b;
            auto *codes = dst + chunk * 512;
            auto *scale = scales + chunk * 32;
            for (unsigned g = 0; g < 4; ++g) {
                for (unsigned i = 0; i < 4; ++i) {
                    const auto *block = src + (4 * i + g) * 34;
                    std::memcpy(scale + (g * 4 + i) * 2, block, 2);
                    for (unsigned j = 0; j < 8; ++j)
                        std::memcpy(codes + (g * 8 + j) * 16 + i * 4, block + 2 + j * 4, 4);
                }
            }
        }
        // Keep short K tails contiguous and avoid padding between rows.
        for (std::size_t c = 0; c < tail; c += 32, src += 34) {
            std::memcpy(last_codes + r * tail + c, src + 2, 32);
            std::memcpy(last_scales + (r * tail + c) / 16, src, 2);
        }
    }
}

inline std::uint32_t read32(const std::uint8_t *a) {
    std::uint32_t word;
    std::memcpy(&word, a, sizeof(word));
    return word;
}

inline std::uint32_t signed_codes(const std::uint8_t *src, unsigned part, unsigned group, unsigned offset) {
    const auto lo = read32(src + 64 * part + (group % 2) * 32 + offset) >> (4 * (group / 2));
    // Each 128-column half has 64 bytes of low bits and 32 of high bits.
    const auto hi = read32(src + 128 + 32 * part + offset) >> (2 * group);
    const auto q = ((lo & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4)) ^ 0x20202020u;
    return (q & 63u) | ((q >> 2) & 0xfc0u) |
           ((q >> 4) & 0x3f000u) | ((q >> 6) & 0xfc0000u);
}

inline void pack6(std::uint8_t *dst, const std::uint8_t *src, std::size_t blocks) {
    auto *high = dst + blocks * 128;
    auto *scales = high + blocks * 64;
    auto *d = scales + blocks * 16;
    for (std::size_t b = 0; b < blocks; ++b, src += 210) {
        for (unsigned i = 0; i < 8; ++i) {
            scales[b * 16 + 2 * i]     = src[192 + i];
            scales[b * 16 + 2 * i + 1] = src[200 + i];
        }
        std::memcpy(d + b * 2, src + 208, 2);
        for (unsigned lane = 0; lane < 32; ++lane) {
            const unsigned g = lane / 8, j = (lane % 8) * 4;
            const auto a = signed_codes(src, 0, g, j);
            const auto c = signed_codes(src, 1, g, j);
            const std::uint32_t lo = a | (c << 24);
            const std::uint16_t hi = std::uint16_t(c >> 8);
            std::memcpy(dst + b * 128 + lane * 4, &lo, 4);
            std::memcpy(high + b * 64 + lane * 2, &hi, 2);
        }
    }
}
} // namespace detail

// Supply a separate destination of at least size_bytes() bytes. Bind its
// GPU address on a 16-byte boundary. No floating-point conversion occurs.
inline bool pack(void *dst, const void *src, int type, std::uint32_t cols, std::uint32_t rows) {
    const auto bytes = size_bytes(type, cols, rows);
    if (!bytes || !dst || !src || dst == src) return false;
    auto *out = static_cast<std::uint8_t *>(dst);
    auto *in = static_cast<const std::uint8_t *>(src);
    if (type == q8_0) detail::pack8(out, in, cols, rows);
    else detail::pack6(out, in, bytes / 210);
    return true;
}
} // namespace flash_repack
