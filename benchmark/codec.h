#pragma once
#include "layout.h"

using namespace std;

struct CodecResult {
    size_t bitstream_bytes = 0;
    double encode_ms = 0, decode_ms = 0;
    bool ok = false;
};

CodecResult codec_roundtrip(const uint8_t* frames, const Layout& layout, int qp, const char* preset, uint8_t* decoded);
