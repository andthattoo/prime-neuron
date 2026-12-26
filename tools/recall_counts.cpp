// Sufficient statistics for fitting one dereference from final answers only.
// The training workspace can include several hypothetical replacements.
// Rows are [query, writer, event, reader, observed two-bit payload, answer].
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" void recall_counts(const uint8_t* h, const uint8_t* query,
    const uint8_t* target, size_t batch, size_t length, size_t width, int32_t* counts) {
    for (size_t b=0;b<batch;++b,h+=length*width) {
        const auto* start = h;
        auto* out=counts + query[b]*width*4*width*16;
        // A missing event reads the all-zero reset snapshot.
        const uint8_t* last[4*64]{};
        for(size_t t=0;t<length;++t) {
            const auto* row=start+t*width;
            for(size_t i=0;i<width;++i) last[4*i+row[i]]=row;
        }
        for (size_t slot=0;slot<4*width;++slot) {
            const auto* row=last[slot];
            for(size_t r=0;r<width;++r,out+=16)
                ++out[4*(row ? row[r] : 0)+target[b]];
        }
    }
}
