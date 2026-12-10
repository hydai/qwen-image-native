#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string>
#include <zlib.h>

inline bool write_png_rgba(const std::string& path, const uint8_t* rgba, int width, int height) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    auto write_be32 = [&](uint32_t v) {
        uint8_t b[4] = { (uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v };
        fwrite(b, 1, 4, f);
    };
    auto write_chunk = [&](const char type[4], const uint8_t* data, uint32_t len) {
        write_be32(len);
        fwrite(type, 1, 4, f);
        if (len > 0) fwrite(data, 1, len, f);
        uint32_t c = crc32(0L, Z_NULL, 0);
        c = crc32(c, (const Bytef*)type, 4);
        if (len > 0) c = crc32(c, (const Bytef*)data, len);
        write_be32(c);
    };

    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);

    uint8_t ihdr[13];
    ihdr[0] = (width >> 24) & 0xFF; ihdr[1] = (width >> 16) & 0xFF;
    ihdr[2] = (width >> 8) & 0xFF;  ihdr[3] = width & 0xFF;
    ihdr[4] = (height >> 24) & 0xFF; ihdr[5] = (height >> 16) & 0xFF;
    ihdr[6] = (height >> 8) & 0xFF;  ihdr[7] = height & 0xFF;
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    write_chunk("IHDR", ihdr, 13);

    size_t row_bytes = (size_t)width * 4;
    std::vector<uint8_t> raw((row_bytes + 1) * height);
    for (int y = 0; y < height; ++y) {
        raw[y * (row_bytes + 1)] = 0; // filter type None
        memcpy(&raw[y * (row_bytes + 1) + 1], rgba + (size_t)y * row_bytes, row_bytes);
    }

    uLongf comp_len = compressBound((uLong)raw.size());
    std::vector<uint8_t> comp(comp_len);
    if (compress2(comp.data(), &comp_len, raw.data(), (uLong)raw.size(), 1) != Z_OK) {
        fclose(f);
        return false;
    }
    write_chunk("IDAT", comp.data(), (uint32_t)comp_len);
    write_chunk("IEND", nullptr, 0);
    fclose(f);
    return true;
}
