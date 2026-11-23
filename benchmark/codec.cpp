#include "codec.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <sys/stat.h>

using namespace std;

static double now_ms() {
    using namespace chrono;
    return duration<double, milli>(steady_clock::now().time_since_epoch()).count();
}

CodecResult codec_roundtrip(const uint8_t* frames, const Layout& layout, int qp,
                            const char* preset, uint8_t* decoded) {
    CodecResult result;
    const string dir = "/tmp/tcomp_codec";
    mkdir(dir.c_str(), 0755);
    string raw_path = dir + "/frames.y", hevc_path = dir + "/frames.hevc",
                decoded_path = dir + "/decoded.y";

    FILE* file = fopen(raw_path.c_str(), "wb");
    if (!file) return result;
    fwrite(frames, 1, layout.frames_bytes(), file);
    fclose(file);

    string x265_params = qp < 0 ? "lossless=1:log-level=error"
                               : "qp=" + to_string(qp) + ":log-level=error";
    char cmd[2048];
    snprintf(cmd, sizeof cmd,
             "ffmpeg -loglevel error -y -f rawvideo -pix_fmt gray -s %dx%d "
             "-i '%s' -c:v libx265 -preset %s -x265-params %s -f hevc '%s'",
             layout.frame_width, layout.frame_height, raw_path.c_str(), preset, x265_params.c_str(), hevc_path.c_str());
    double t0 = now_ms();
    if (system(cmd) != 0) {
        fprintf(stderr, "encode failed: %s\n", cmd);
        return result;
    }
    result.encode_ms = now_ms() - t0;
    struct stat file_stat;
    result.bitstream_bytes = stat(hevc_path.c_str(), &file_stat) == 0 ? file_stat.st_size : 0;

    snprintf(cmd, sizeof cmd,
             "ffmpeg -loglevel error -y -i '%s' -f rawvideo -pix_fmt gray '%s'",
             hevc_path.c_str(), decoded_path.c_str());
    t0 = now_ms();
    if (system(cmd) != 0) {
        fprintf(stderr, "decode failed: %s\n", cmd);
        return result;
    }
    result.decode_ms = now_ms() - t0;

    file = fopen(decoded_path.c_str(), "rb");
    if (!file) return result;
    size_t bytes_read = fread(decoded, 1, layout.frames_bytes(), file);
    fclose(file);
    result.ok = (bytes_read == layout.frames_bytes());
    if (!result.ok) fprintf(stderr, "decoded %zu bytes, expected %zu\n", bytes_read, layout.frames_bytes());
    return result;
}
